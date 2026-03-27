"""FLAVA vision encoder wrapper for Proxy-FDA.

Wraps the FLAVA image encoder (loaded via HuggingFace transformers) for fine-tuning.

Same interface as CLIPVisionWrapper:
  - forward(x, return_features=False) → (features, logits) or logits
  - from_pretrained(num_classes): loads FLAVA weights
  - from_encoder(encoder, feature_dim, num_classes): mock-friendly constructor

Used in Table 5 (multiple architecture comparison).
"""
