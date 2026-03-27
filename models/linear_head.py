"""Classification heads for CLIP fine-tuning.

LinearHead       — plain nn.Linear, random init.
ZeroShotHead     — weights from CLIP text encoder applied to class name templates.
LinearProbeHead  — train a linear probe on frozen features, return the head.

Convention (from paper):
  LP-FT, FDA, Proxy-FDA, L2SP, LDIFS → LinearProbeHead init
  Naive fine-tuning                   → ZeroShotHead init
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# LinearHead
# ---------------------------------------------------------------------------

class LinearHead(nn.Linear):
    """Minimal linear classification head (nn.Linear wrapper).

    Using nn.Linear directly means it integrates transparently with the rest
    of PyTorch (parameter counting, state_dict, etc.).
    """

    def __init__(self, feature_dim: int, num_classes: int, bias: bool = True):
        super().__init__(feature_dim, num_classes, bias=bias)
        # Kaiming uniform is fine for a randomly-initialised probe
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)


# ---------------------------------------------------------------------------
# ZeroShotHead
# ---------------------------------------------------------------------------

class ZeroShotHead(nn.Linear):
    """Classifier whose weights are CLIP text embeddings for class names.

    Each row of the weight matrix is the mean-pooled, L2-normalised text
    embedding of the prompt "a photo of a {class_name}" (and optionally
    several other templates), computed by the CLIP text encoder.

    This is the standard zero-shot CLIP classification head and is used as
    the initialisation for naive end-to-end fine-tuning.

    Note: requires a real CLIP model — server-only in practice.
    """

    # Prompt templates following the standard CLIP zero-shot protocol
    TEMPLATES = [
        "a photo of a {}.",
        "a bad photo of a {}.",
        "a photo of many {}.",
        "a photo of the {}.",
        "a photo of a small {}.",
        "a photo of a large {}.",
        "a drawing of a {}.",
        "a cropped photo of a {}.",
    ]

    def __init__(
        self,
        class_names: List[str],
        clip_model,  # open_clip model with .encode_text() and .tokenizer
        tokenizer=None,
        device: Optional[torch.device] = None,
        use_all_templates: bool = False,
    ):
        """
        Args:
            class_names:       List of human-readable class name strings.
            clip_model:        open_clip model instance (needs encode_text).
            tokenizer:         open_clip tokenizer. If None, inferred from model.
            device:            Target device. Auto-detected if None.
            use_all_templates: If True, average embeddings over all TEMPLATES;
                               if False, use only the first ("a photo of a {}.")
        """
        feature_dim = clip_model.text_projection.shape[1]
        num_classes = len(class_names)
        super().__init__(feature_dim, num_classes, bias=False)

        if device is None:
            device = next(clip_model.parameters()).device

        import open_clip as _oc

        if tokenizer is None:
            # open_clip >= 2.20 exposes get_tokenizer
            arch = getattr(clip_model, "arch", "ViT-B/32")
            tokenizer = _oc.get_tokenizer(arch)

        templates = self.TEMPLATES if use_all_templates else [self.TEMPLATES[0]]

        clip_model.eval()
        weights = []
        with torch.no_grad():
            for cls_name in class_names:
                embeddings = []
                for tmpl in templates:
                    text = tokenizer([tmpl.format(cls_name)]).to(device)
                    emb = clip_model.encode_text(text)          # [1, d]
                    emb = emb / emb.norm(dim=-1, keepdim=True)  # L2-normalise
                    embeddings.append(emb)
                # Mean across templates, then re-normalise
                cls_emb = torch.stack(embeddings, dim=0).mean(0)  # [1, d]
                cls_emb = cls_emb / cls_emb.norm(dim=-1, keepdim=True)
                weights.append(cls_emb.squeeze(0))  # [d]

        weight_matrix = torch.stack(weights, dim=0)  # [C, d]
        self.weight = nn.Parameter(weight_matrix)


# ---------------------------------------------------------------------------
# Linear Probe training
# ---------------------------------------------------------------------------

def train_linear_probe(
    frozen_model: nn.Module,
    train_loader: DataLoader,
    feature_dim: int,
    num_classes: int,
    epochs: int = 100,
    lr: float = 0.1,
    device: Optional[torch.device] = None,
) -> LinearHead:
    """Train a linear probe on frozen features and return the trained head.

    Protocol (from paper / Kumar et al. 2022):
      - SGD, momentum=0.9, weight_decay=0, cosine LR schedule
      - Batch size inherited from train_loader
      - Features extracted once per mini-batch from frozen_model

    Args:
        frozen_model: Any model with forward(x, return_features=True) → (feats, _).
                      Must already be in eval mode and have no gradients.
        train_loader: DataLoader over the training set (images, labels).
        feature_dim:  Dimensionality of features from frozen_model.
        num_classes:  Number of classes.
        epochs:       Training epochs (default 100).
        lr:           Initial SGD learning rate (default 0.1).
        device:       Target device. Auto-detected if None.

    Returns:
        Trained LinearHead (nn.Linear subclass) on CPU.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    head = LinearHead(feature_dim, num_classes).to(device)
    frozen_model = frozen_model.to(device).eval()

    optimizer = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9, weight_decay=0.0)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        head.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                result = frozen_model(images, return_features=True)
                # Accept (features, logits) or bare feature tensor
                features = result[0] if isinstance(result, (tuple, list)) else result

            logits = head(features)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

    return head.cpu()


# ---------------------------------------------------------------------------
# LinearProbeHead convenience wrapper
# ---------------------------------------------------------------------------

def build_linear_probe_head(
    frozen_model: nn.Module,
    train_loader: DataLoader,
    feature_dim: int,
    num_classes: int,
    epochs: int = 100,
    lr: float = 0.1,
    device: Optional[torch.device] = None,
) -> LinearHead:
    """Convenience alias for train_linear_probe.

    Trains a linear probe on frozen features and returns a LinearHead whose
    weights are initialised from the trained probe. This is the standard
    LP-FT initialisation used by all regularisation methods in the paper.
    """
    return train_linear_probe(
        frozen_model, train_loader, feature_dim, num_classes, epochs, lr, device
    )
