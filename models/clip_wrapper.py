"""CLIP vision encoder wrapper for fine-tuning with Proxy-FDA.

Two construction paths:
  CLIPVisionWrapper.from_pretrained(arch, pretrained, num_classes)
      Loads real CLIP weights via open_clip. Works on laptop (CPU) and server
      (CUDA), but downloads 400 MB–2 GB on first use.

  CLIPVisionWrapper.from_encoder(encoder, feature_dim, num_classes)
      Wraps any nn.Module that outputs [B, feature_dim] tensors. Intended for
      laptop unit tests with a tiny mock — no weight download needed.

Feature dimension by architecture:
  ViT-B/32  → 512
  ViT-B/16  → 512
  ViT-L/14  → 768
  RN50      → 1024
"""

import copy
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


# Feature dimensions for standard CLIP architectures
CLIP_FEATURE_DIMS = {
    "ViT-B/32": 512,
    "ViT-B/16": 512,
    "ViT-L/14": 768,
    "RN50": 1024,
}


class CLIPVisionWrapper(nn.Module):
    """Wraps a vision encoder for fine-tuning with Proxy-FDA regularization.

    Attributes:
        feature_dim (int): Dimensionality of the feature vectors.
        num_classes (int): Number of output classes.
        arch (str | None): Architecture name (set by from_pretrained).
    """

    def __init__(
        self,
        encoder: nn.Module,
        feature_dim: int,
        head: nn.Module,
        arch: Optional[str] = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.feature_dim = feature_dim
        self.num_classes = head.out_features if hasattr(head, "out_features") else None
        self.arch = arch

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        arch: str,
        num_classes: int,
        pretrained: str = "openai",
        head: Optional[nn.Module] = None,
    ) -> "CLIPVisionWrapper":
        """Load a real CLIP vision encoder via open_clip.

        Args:
            arch:        CLIP architecture, e.g. 'ViT-B/32', 'ViT-B/16',
                         'ViT-L/14', 'RN50'.
            num_classes: Number of output classes for the linear head.
            pretrained:  Pretrained weights source (default 'openai').
            head:        Optional pre-built classification head. When None a
                         fresh LinearHead is attached.

        Returns:
            CLIPVisionWrapper ready for fine-tuning.
        """
        import open_clip  # deferred — avoids import cost on laptop if not needed

        model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        visual = model.visual  # the raw vision encoder module

        feature_dim = CLIP_FEATURE_DIMS.get(arch)
        if feature_dim is None:
            # Infer by doing a probe forward pass on CPU
            with torch.no_grad():
                probe = torch.zeros(1, 3, 224, 224)
                out = visual(probe)
                feature_dim = out.shape[-1]

        if head is None:
            from models.linear_head import LinearHead
            head = LinearHead(feature_dim, num_classes)

        return cls(visual, feature_dim, head, arch=arch)

    @classmethod
    def from_encoder(
        cls,
        encoder: nn.Module,
        feature_dim: int,
        num_classes: int,
        head: Optional[nn.Module] = None,
    ) -> "CLIPVisionWrapper":
        """Wrap any nn.Module encoder — designed for mock/unit-test use.

        Args:
            encoder:     Any module that maps [B, C, H, W] → [B, feature_dim].
            feature_dim: Output dimensionality of the encoder.
            num_classes: Number of output classes.
            head:        Optional classification head. Defaults to LinearHead.
        """
        if head is None:
            from models.linear_head import LinearHead
            head = LinearHead(feature_dim, num_classes)

        return cls(encoder, feature_dim, head, arch=None)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self, x: torch.Tensor, return_features: bool = True
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Run a forward pass through encoder and classification head.

        Args:
            x:               Input image tensor [B, C, H, W].
            return_features: When True, returns (features, logits); when False,
                             returns only logits.

        Returns:
            If return_features=True:  (features [B, d], logits [B, C])
            If return_features=False: logits [B, C]
        """
        features = self.encoder(x)

        # open_clip ViT encoders sometimes return a tuple (cls_token, patch_tokens)
        if isinstance(features, tuple):
            features = features[0]

        # Ensure 2-D: some encoders return [B, d, 1, 1] (ResNet-style)
        if features.dim() > 2:
            features = features.flatten(1)

        logits = self.head(features)

        if return_features:
            return features, logits
        return logits

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def set_head(self, head: nn.Module) -> None:
        """Replace the classification head in-place.

        Args:
            head: New classification head (typically LinearHead or ZeroShotHead).
        """
        self.head = head
        if hasattr(head, "out_features"):
            self.num_classes = head.out_features

    def get_frozen_copy(self) -> "CLIPVisionWrapper":
        """Return a deep copy with ALL parameters frozen (requires_grad=False).

        The returned model is a fully independent object — modifying the
        original's weights will not affect the frozen copy, and vice versa.
        This is used to keep the pre-trained reference model fixed throughout
        fine-tuning.
        """
        frozen = copy.deepcopy(self)
        for param in frozen.parameters():
            param.requires_grad_(False)
        frozen.eval()
        return frozen

    def trainable_parameters(self):
        """Yield only the parameters that require gradients."""
        return (p for p in self.parameters() if p.requires_grad)

    def extra_repr(self) -> str:
        return (
            f"arch={self.arch!r}, feature_dim={self.feature_dim}, "
            f"num_classes={self.num_classes}"
        )
