# Phase 2: Model Wrappers & Linear Heads

## models/clip_wrapper.py

```python
class CLIPVisionWrapper(nn.Module):
    """Wraps a vision encoder for fine-tuning with FDA regularization.
    
    Two construction paths:
    - from_pretrained(arch, pretrained, num_classes): loads real CLIP (SERVER ONLY)
    - from_encoder(encoder, feature_dim, num_classes): wraps any encoder (laptop-safe with mocks)
    """
```

**Must support:**
- Architectures: ViT-B/32 (d=512), ViT-B/16 (d=512), ViT-L/14 (d=768), RN50 (d=1024)
- `forward(x, return_features=True)` → `(features [B, d], logits [B, C])` or just logits
- `set_head(head)` — swap classification head
- `get_frozen_copy()` — returns `deepcopy` with ALL `requires_grad=False`
- Frozen and trainable copies are fully independent objects
- Use `open_clip` library: `open_clip.create_model_and_transforms(arch, pretrained='openai')`
- Features = output of vision encoder BEFORE projection head (the `[CLS]` token output for ViTs)

## models/linear_head.py

Three head initialization strategies:

1. **LinearHead**: plain `nn.Linear(feature_dim, num_classes)` with random init
2. **ZeroShotHead**: weights from CLIP text encoder
   - For each class name, encode `"a photo of a {class_name}"` using CLIP text encoder
   - Use resulting text embeddings as classifier weight rows
   - Normalize weights
3. **LinearProbeHead**: train a linear probe on frozen features
   - `train_linear_probe(frozen_model, train_loader, feature_dim, num_classes, epochs=100, lr=0.1, device='cpu')`
   - SGD, momentum=0.9, weight_decay=0, cosine LR, batch 256
   - Return the trained `nn.Linear` layer

**Convention:** LP-FT and all regularization methods use LinearProbeHead init. Naive fine-tuning uses ZeroShotHead init.

## models/dinov2_wrapper.py, mae_wrapper.py, flava_wrapper.py

Same interface as CLIPVisionWrapper but loading different models. Lower priority — implement after Table 1 works with CLIP. Use `timm` or `transformers` to load these.

- DINOv2: ViT-B/14 (d=768), ViT-L/14 (d=1024) — use `torch.hub.load('facebookresearch/dinov2')`
- MAE: ViT-B/16 (d=768), ViT-L/16 (d=1024) — use `timm`
- FLAVA: ViT-B/16 — use `transformers`

## Verification (laptop-safe 🖥️)

```python
import torch, torch.nn as nn
from models.clip_wrapper import CLIPVisionWrapper
from models.linear_head import LinearHead

# Mock encoder for laptop testing
class MockEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3*224*224, 512)
    def forward(self, x):
        return self.fc(x.flatten(1))

model = CLIPVisionWrapper.from_encoder(MockEncoder(), feature_dim=512, num_classes=10)
x = torch.randn(4, 3, 224, 224)
feats, logits = model(x, return_features=True)
assert feats.shape == (4, 512)
assert logits.shape == (4, 10)

# Test frozen copy independence
frozen = model.get_frozen_copy()
assert all(not p.requires_grad for p in frozen.parameters())
# Modify original, verify frozen is unaffected
with torch.no_grad():
    list(model.parameters())[0].add_(1.0)
feats_orig, _ = model(x, return_features=True)
feats_frozen, _ = frozen(x, return_features=True)
assert not torch.allclose(feats_orig, feats_frozen), "Frozen copy should be independent"

# Test head swap
new_head = LinearHead(512, 20)
model.set_head(new_head)
_, logits = model(x, return_features=True)
assert logits.shape == (4, 20)
```
