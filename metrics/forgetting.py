"""ΔLP (concept forgetting) metric computation.

ΔLP = ALP(fine-tuned model) - ALP(pre-trained model)  on dataset D ≠ D_ft

ALP (Accuracy of Linear Probe) is computed by:
  1. Extracting features from ALL training samples using the frozen model
  2. Training a linear classifier on those features:
       SGD, lr=0.1, momentum=0.9, weight_decay=0, 100 epochs, cosine schedule
       batch size=256
  3. Evaluating on the test set → ALP

Negative ΔLP = concept forgetting.
Positive ΔLP = positive forward transfer.

Optimization: pre-trained ALP values never change → cache them in
  results/cache/alp_{model_name}_{dataset}.json
and reuse across all fine-tuning runs. Only fine-tuned model ALP
needs recomputation at each evaluation checkpoint.
"""

import json
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _extract_features(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Extract all features and labels from a dataloader using no_grad."""
    feats_list = []
    labels_list = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch[0], batch[1]
            images = images.to(device)
            out = model(images, return_features=True)
            # Support (features, logits) tuple or bare features tensor
            if isinstance(out, (tuple, list)):
                feats = out[0]
            else:
                feats = out
            feats_list.append(feats.cpu())
            labels_list.append(labels.cpu())
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


# ---------------------------------------------------------------------------
# Linear probe training + evaluation
# ---------------------------------------------------------------------------

def compute_alp(
    model: nn.Module,
    train_dataset,
    test_dataset,
    feature_dim: int,
    num_classes: int,
    device: torch.device,
    epochs: int = 100,
    lr: float = 0.1,
    batch_size: int = 256,
) -> float:
    """Train a linear probe on frozen features and return test accuracy.

    Protocol (matches paper):
      - Extract ALL train/test features with torch.no_grad()
      - Train nn.Linear (no bias is allowed by default in nn.Linear) for
        `epochs` epochs using SGD(lr, momentum=0.9, weight_decay=0)
        with a cosine annealing LR schedule
      - Return top-1 test accuracy as a float in [0, 1]

    Args:
        model:         Encoder to evaluate (must accept return_features=True).
        train_dataset: Training dataset (images, labels, ...).
        test_dataset:  Test/eval dataset.
        feature_dim:   Dimensionality of the feature vectors.
        num_classes:   Number of target classes.
        device:        Torch device.
        epochs:        Linear probe training epochs (default 100).
        lr:            Initial SGD learning rate (default 0.1).
        batch_size:    Mini-batch size for feature extraction (default 256).

    Returns:
        Top-1 test accuracy in [0, 1].
    """
    model.eval()
    model = model.to(device)

    # ── 1. Extract features ─────────────────────────────────────────────────
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=False)

    train_feats, train_labels = _extract_features(model, train_loader, device)
    test_feats,  test_labels  = _extract_features(model, test_loader,  device)

    # ── 2. Build feature DataLoaders ────────────────────────────────────────
    feat_train_loader = DataLoader(
        TensorDataset(train_feats, train_labels),
        batch_size=batch_size, shuffle=True,
    )

    # ── 3. Linear probe ──────────────────────────────────────────────────────
    head = nn.Linear(feature_dim, num_classes).to(device)
    nn.init.zeros_(head.bias)
    optimizer = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9,
                                weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=0.0
    )

    head.train()
    for _ in range(epochs):
        for x_batch, y_batch in feat_train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(head(x_batch), y_batch)
            loss.backward()
            optimizer.step()
        scheduler.step()

    # ── 4. Test accuracy ─────────────────────────────────────────────────────
    head.eval()
    correct = total = 0
    with torch.no_grad():
        # Process test features in batches to avoid OOM on large datasets
        n_test = test_feats.shape[0]
        for start in range(0, n_test, batch_size):
            x = test_feats[start:start + batch_size].to(device)
            y = test_labels[start:start + batch_size]
            preds = head(x).argmax(dim=1).cpu()
            correct += (preds == y).sum().item()
            total   += y.shape[0]

    return correct / total


# ---------------------------------------------------------------------------
# ALP cache
# ---------------------------------------------------------------------------

def _cache_path(cache_dir: str, model_name: str, dataset_name: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    safe_model = model_name.replace("/", "_").replace(":", "_")
    return os.path.join(cache_dir, f"alp_{safe_model}_{dataset_name}.json")


def load_cached_alp(
    cache_dir: str,
    model_name: str,
    dataset_name: str,
) -> Optional[float]:
    """Load a cached pre-trained ALP value.  Returns None if not cached."""
    path = _cache_path(cache_dir, model_name, dataset_name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return float(data["alp"])


def save_cached_alp(
    alp: float,
    cache_dir: str,
    model_name: str,
    dataset_name: str,
) -> None:
    """Persist a pre-trained ALP value to the cache."""
    path = _cache_path(cache_dir, model_name, dataset_name)
    with open(path, "w") as f:
        json.dump({"alp": alp, "model": model_name, "dataset": dataset_name}, f)


# ---------------------------------------------------------------------------
# ΔLP
# ---------------------------------------------------------------------------

def compute_delta_lp(
    model_ft: nn.Module,
    model_pt: nn.Module,
    train_dataset,
    test_dataset,
    feature_dim: int,
    num_classes: int,
    device: torch.device,
    # Optional cache args (skip caching if None)
    cache_dir: Optional[str] = None,
    model_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    epochs: int = 100,
    lr: float = 0.1,
) -> float:
    """Compute ΔLP = ALP(fine-tuned) − ALP(pre-trained).

    Negative ΔLP means concept forgetting; positive means forward transfer.

    The pre-trained ALP is expensive but constant: if cache_dir, model_name,
    and dataset_name are all provided, the value is loaded from / saved to
    a JSON cache so it only needs to be computed once.

    Args:
        model_ft:     Fine-tuned encoder.
        model_pt:     Frozen pre-trained encoder.
        train_dataset: Training set for the evaluation dataset (not the
                       fine-tuning dataset).
        test_dataset:  Test set for the evaluation dataset.
        feature_dim:   Feature dimensionality.
        num_classes:   Number of classes in the evaluation dataset.
        device:        Torch device.
        cache_dir:     Directory for the ALP JSON cache.
        model_name:    Model identifier (e.g. 'ViT-B/32') for the cache key.
        dataset_name:  Dataset identifier (e.g. 'imagenet') for the cache key.
        epochs:        Linear probe training epochs.
        lr:            Linear probe initial learning rate.

    Returns:
        ΔLP as a float.
    """
    # Fine-tuned ALP — always recomputed
    alp_ft = compute_alp(
        model_ft, train_dataset, test_dataset,
        feature_dim, num_classes, device,
        epochs=epochs, lr=lr,
    )

    # Pre-trained ALP — use cache when available
    alp_pt: Optional[float] = None
    use_cache = (cache_dir is not None and model_name is not None
                 and dataset_name is not None)
    if use_cache:
        alp_pt = load_cached_alp(cache_dir, model_name, dataset_name)

    if alp_pt is None:
        alp_pt = compute_alp(
            model_pt, train_dataset, test_dataset,
            feature_dim, num_classes, device,
            epochs=epochs, lr=lr,
        )
        if use_cache:
            save_cached_alp(alp_pt, cache_dir, model_name, dataset_name)

    return alp_ft - alp_pt
