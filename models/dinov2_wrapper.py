"""DINOv2 vision encoder wrapper for Proxy-FDA.

Wraps DINOv2 (loaded via torch.hub or transformers) for fine-tuning.

Same interface as CLIPVisionWrapper:
  - forward(x, return_features=False) → (features, logits) or logits
  - from_pretrained(arch, num_classes): loads DINOv2 weights
  - from_encoder(encoder, feature_dim, num_classes): mock-friendly constructor

Used in Table 5 (multiple architecture comparison) with ImageNet fine-tuning
and ΔLP evaluation on 5 held-out datasets.
"""
