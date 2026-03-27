"""MAE (Masked Autoencoder) vision encoder wrapper for Proxy-FDA.

Wraps a MAE encoder (loaded via timm or HuggingFace) for fine-tuning.

Same interface as CLIPVisionWrapper:
  - forward(x, return_features=False) → (features, logits) or logits
  - from_pretrained(arch, num_classes): loads MAE weights
  - from_encoder(encoder, feature_dim, num_classes): mock-friendly constructor

Used in Table 5 (multiple architecture comparison).
"""
