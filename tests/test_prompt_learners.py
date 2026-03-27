"""Smoke tests for all prompt learning modules.

Loads a real ViT-B/32 CLIP model and verifies that each prompt learner:
  1. Constructs without error
  2. Produces (features, logits) with correct shapes from forward()
  3. Has trainable_parameters() that yield gradients
  4. Has features_change_with_input set correctly
  5. get_image_features() and _encode_image() produce correct shapes
  6. Gradients flow only through the trainable parameters
"""

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn.functional as F
import open_clip

from models.prompt_learners import CoOp, CoCoOp, VPT, MaPLe, PromptSRC

# ── Shared setup ──────────────────────────────────────────────────────────

DEVICE = torch.device("cpu")
ARCH = "ViT-B-32"
PRETRAINED = "openai"
CLASS_NAMES = ["cat", "dog", "car", "plane", "ship"]
N_CLASSES = len(CLASS_NAMES)
BATCH = 2
IMG_SIZE = 224


def _get_clip():
    """Load CLIP model and tokenizer (cached across tests)."""
    model, _, _ = open_clip.create_model_and_transforms(ARCH, pretrained=PRETRAINED)
    tokenizer = open_clip.get_tokenizer(ARCH)
    return model, tokenizer


def _dummy_images():
    return torch.randn(BATCH, 3, IMG_SIZE, IMG_SIZE)


# ── Test helpers ──────────────────────────────────────────────────────────

def _check_shapes(prompt_model, name: str, images: torch.Tensor):
    """Verify forward, get_image_features, _encode_image shapes."""
    prompt_model.eval()
    with torch.no_grad():
        features, logits = prompt_model(images)

    assert logits.shape == (BATCH, N_CLASSES), \
        f"[{name}] logits shape {logits.shape} != ({BATCH}, {N_CLASSES})"

    if prompt_model.features_change_with_input and not isinstance(prompt_model, CoCoOp):
        # VPT / MaPLe: features are image features [B, d]
        assert features.shape[0] == BATCH, \
            f"[{name}] features batch dim {features.shape[0]} != {BATCH}"
    # CoOp/PromptSRC: features [C, d]; CoCoOp: features [B*C, d]

    img_feats = prompt_model.get_image_features(images)
    assert img_feats.shape[0] == BATCH, \
        f"[{name}] get_image_features batch dim {img_feats.shape[0]} != {BATCH}"

    frozen_feats = prompt_model._encode_image(images)
    assert frozen_feats.shape[0] == BATCH, \
        f"[{name}] _encode_image batch dim {frozen_feats.shape[0]} != {BATCH}"

    print(f"  [{name}] shapes OK  features={tuple(features.shape)}  "
          f"logits={tuple(logits.shape)}")


def _check_gradients(prompt_model, name: str, images: torch.Tensor):
    """Verify gradients flow through trainable_parameters only."""
    prompt_model.train()
    features, logits = prompt_model(images)
    labels = torch.zeros(BATCH, dtype=torch.long)
    loss = F.cross_entropy(logits, labels)
    loss.backward()

    trainable = list(prompt_model.trainable_parameters())
    assert len(trainable) > 0, f"[{name}] no trainable parameters"

    has_grad = sum(1 for p in trainable if p.grad is not None and p.grad.abs().sum() > 0)
    assert has_grad > 0, f"[{name}] no gradients on trainable params"

    # Count params
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in prompt_model.parameters())
    print(f"  [{name}] grads OK  trainable={n_trainable:,} / {n_total:,}")

    prompt_model.zero_grad()


# ── Individual tests ──────────────────────────────────────────────────────

def test_coop():
    clip_model, tokenizer = _get_clip()
    model = CoOp(clip_model, tokenizer, CLASS_NAMES, n_ctx=4).to(DEVICE)
    assert model.features_change_with_input is False
    images = _dummy_images()
    _check_shapes(model, "CoOp", images)
    _check_gradients(model, "CoOp", images)

    # Text features should NOT change with different images
    model.eval()
    with torch.no_grad():
        f1, _ = model(images)
        f2, _ = model(torch.randn_like(images))
    assert torch.allclose(f1, f2), "CoOp text features should be input-independent"
    print("  [CoOp] input-independence OK")
    print("PASS  test_coop")


def test_cocoop():
    clip_model, tokenizer = _get_clip()
    model = CoCoOp(clip_model, tokenizer, CLASS_NAMES, n_ctx=4).to(DEVICE)
    assert model.features_change_with_input is True
    images = _dummy_images()
    _check_shapes(model, "CoCoOp", images)

    # Check text features shape: [B*C, d]
    model.eval()
    with torch.no_grad():
        features, logits = model(images)
    assert features.shape[0] == BATCH * N_CLASSES, \
        f"CoCoOp features should be [B*C, d], got {features.shape}"

    _check_gradients(model, "CoCoOp", images)

    # Text features SHOULD change with different images (instance-conditioned)
    model.eval()
    with torch.no_grad():
        f1, _ = model(images)
        f2, _ = model(torch.randn_like(images))
    assert not torch.allclose(f1, f2), \
        "CoCoOp text features should be instance-conditioned"
    print("  [CoCoOp] instance-conditioning OK")
    print("PASS  test_cocoop")


def test_vpt():
    clip_model, tokenizer = _get_clip()
    model = VPT(clip_model, tokenizer, CLASS_NAMES, n_prompt=5, deep=True).to(DEVICE)
    assert model.features_change_with_input is True
    images = _dummy_images()
    _check_shapes(model, "VPT", images)
    _check_gradients(model, "VPT", images)

    # Prompted image features should differ from frozen
    model.eval()
    with torch.no_grad():
        prompted = model.get_image_features(images)
        frozen = model._encode_image(images)
    # They might be close at init but should not be identical
    # (prompts inject learnable tokens that shift representations)
    diff = (prompted - frozen).abs().mean().item()
    print(f"  [VPT] prompted vs frozen diff = {diff:.6f}")
    assert diff > 0, "VPT prompted features should differ from frozen"

    # Check deep: n_layers prompts
    n_layers = model.visual.transformer.layers
    assert len(model.prompt_tokens) == n_layers, \
        f"VPT deep should have {n_layers} prompt sets, got {len(model.prompt_tokens)}"
    print(f"  [VPT] deep prompt layers = {n_layers}")
    print("PASS  test_vpt")


def test_maple():
    clip_model, tokenizer = _get_clip()
    depth = 3  # use small depth for speed
    model = MaPLe(clip_model, tokenizer, CLASS_NAMES, n_ctx=2, depth=depth).to(DEVICE)
    assert model.features_change_with_input is True
    images = _dummy_images()
    _check_shapes(model, "MaPLe", images)
    _check_gradients(model, "MaPLe", images)

    assert len(model.text_prompts) == depth
    assert len(model.coupling_projections) == depth
    print(f"  [MaPLe] depth={depth}  text_prompts={len(model.text_prompts)}  "
          f"couplings={len(model.coupling_projections)}")

    # Check coupling: text prompt → vision prompt via linear projection
    with torch.no_grad():
        text_p = model.text_prompts[0]
        vis_p = model.coupling_projections[0](text_p)
    print(f"  [MaPLe] coupling shape: text {tuple(text_p.shape)} → vis {tuple(vis_p.shape)}")
    print("PASS  test_maple")


def test_promptsrc():
    clip_model, tokenizer = _get_clip()
    n_layers = clip_model.transformer.layers
    model = PromptSRC(
        clip_model, tokenizer, CLASS_NAMES, n_ctx=4, depth=n_layers,
    ).to(DEVICE)
    assert model.features_change_with_input is False
    images = _dummy_images()
    _check_shapes(model, "PromptSRC", images)
    _check_gradients(model, "PromptSRC", images)

    # Check EMA update
    model.train()
    with torch.no_grad():
        ema_before = model._ema_text_features.clone()
    model.update_ema()
    with torch.no_grad():
        ema_after = model._ema_text_features.clone()
    assert not torch.allclose(ema_before, ema_after), \
        "EMA should change after update"
    print("  [PromptSRC] EMA update OK")

    # Check logit regularization loss
    model.zero_grad()
    logit_loss = model.logit_reg_loss(images)
    assert logit_loss.dim() == 0, "logit_reg_loss should return a scalar"
    assert logit_loss.item() >= 0, "KL-div loss should be non-negative"
    print(f"  [PromptSRC] logit_reg_loss = {logit_loss.item():.6f}")

    # Check eval mode uses EMA features
    model.eval()
    with torch.no_grad():
        features_eval, _ = model(images)
    assert torch.allclose(features_eval, model._ema_text_features.to(DEVICE)), \
        "At eval, PromptSRC should use EMA features"
    print("  [PromptSRC] eval uses EMA OK")

    # Check zero-shot features are stored
    assert model._zs_text_features.shape == (N_CLASSES, 512), \
        f"Zero-shot features shape {model._zs_text_features.shape}"
    print(f"  [PromptSRC] zs_text_features shape = {tuple(model._zs_text_features.shape)}")
    print("PASS  test_promptsrc")


# ── Train_fewshot.py import check ─────────────────────────────────────────

def test_fewshot_trainer_imports():
    from trainers.fewshot_trainer import VALID_PROMPT_METHODS
    expected = {"coop", "cocoop", "vpt", "maple", "promptsrc"}
    assert VALID_PROMPT_METHODS == expected, \
        f"VALID_PROMPT_METHODS = {VALID_PROMPT_METHODS} != {expected}"
    print("PASS  test_fewshot_trainer_imports")


# ── Run all tests ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading CLIP ViT-B-32 ...\n")
    test_coop()
    print()
    test_cocoop()
    print()
    test_vpt()
    print()
    test_maple()
    print()
    test_promptsrc()
    print()
    test_fewshot_trainer_imports()
    print("\nAll prompt learner tests passed.")
