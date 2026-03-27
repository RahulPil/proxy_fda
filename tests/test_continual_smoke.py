"""Smoke tests for ContinualTrainer and train_continual.py CLI."""

import copy
import os
import sys
import types

import torch
import torch.nn as nn

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ---------------------------------------------------------------------------
# Helpers: build a minimal mock CLIP wrapper that matches the interface
# expected by ContinualTrainer
# ---------------------------------------------------------------------------

def _make_mock_model(feature_dim=64, num_classes=10, input_flat=48):
    """Return a mock CLIPVisionWrapper-like object with the required interface."""

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(input_flat, feature_dim)
            self.head = nn.Linear(feature_dim, num_classes)
            self._frozen = False

        def forward(self, x, return_features=False):
            flat = x.view(x.size(0), -1)
            # Pad or truncate to match encoder input size
            if flat.shape[1] < input_flat:
                flat = torch.nn.functional.pad(flat, (0, input_flat - flat.shape[1]))
            elif flat.shape[1] > input_flat:
                flat = flat[:, :input_flat]
            feat = self.encoder(flat)
            logits = self.head(feat)
            if return_features:
                return feat, logits
            return logits

        def get_frozen_copy(self):
            m = copy.deepcopy(self)
            m._frozen = True
            for p in m.parameters():
                p.requires_grad_(False)
            return m

        def set_head(self, head):
            self.head = head

        def trainable_parameters(self):
            for p in self.parameters():
                if p.requires_grad:
                    yield p

        # Attribute expected by ContinualTrainer
        def eval(self):
            return super().eval()

        def train(self, mode=True):
            if self._frozen:
                return super().train(False)  # always eval
            return super().train(mode)

    return MockModel()


# ---------------------------------------------------------------------------
# 1. resolve_sequence
# ---------------------------------------------------------------------------

def test_resolve_sequence():
    from scripts.train_continual import resolve_sequence, SEQUENCES, SEQUENCE_INDEX

    # Integer shorthand
    key, seq = resolve_sequence("0")
    assert key == SEQUENCE_INDEX[0]
    assert seq == SEQUENCES[key]

    # Named
    key2, seq2 = resolve_sequence("svhn_cifar100_resisc45")
    assert key2 == "svhn_cifar100_resisc45"
    assert seq2 == ["svhn", "cifar100", "resisc45"]

    # Out-of-range
    try:
        resolve_sequence("99")
        assert False, "should raise"
    except ValueError:
        pass

    # Unknown name
    try:
        resolve_sequence("bad_name")
        assert False, "should raise"
    except ValueError:
        pass

    print("PASS  test_resolve_sequence")


# ---------------------------------------------------------------------------
# 2. SEQUENCES completeness
# ---------------------------------------------------------------------------

def test_sequences_structure():
    from scripts.train_continual import SEQUENCES, SEQUENCE_INDEX
    assert len(SEQUENCES) == 3
    assert len(SEQUENCE_INDEX) == 3
    for key, seq in SEQUENCES.items():
        assert len(seq) == 3
        assert "svhn" == seq[0], "All sequences start with svhn"
        assert "resisc45" == seq[2], "All sequences end with resisc45"
    print("PASS  test_sequences_structure")


# ---------------------------------------------------------------------------
# 3. model_pt is never modified during a mock training step
# ---------------------------------------------------------------------------

def test_model_pt_frozen():
    """After a mock backward pass the pre-trained model's weights must not change."""
    mock_ft = _make_mock_model(feature_dim=8, num_classes=3)
    mock_pt = mock_ft.get_frozen_copy()

    # Capture initial weights
    pt_params_before = {
        n: p.data.clone() for n, p in mock_pt.named_parameters()
    }

    # Simulate a training step with mock data
    optimizer = torch.optim.SGD(mock_ft.trainable_parameters(), lr=0.01)
    x = torch.randn(4, 3, 4, 4)  # fake images
    feat_pt = mock_pt(x, return_features=True)[0].detach()
    feat_ft, logits = mock_ft(x, return_features=True)
    labels = torch.zeros(4, dtype=torch.long)
    loss = nn.functional.cross_entropy(logits, labels) + 0.1 * (feat_ft - feat_pt).pow(2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Verify model_pt unchanged
    for name, p in mock_pt.named_parameters():
        assert torch.equal(p.data, pt_params_before[name]), \
            f"model_pt parameter {name} changed!"

    print("PASS  test_model_pt_frozen")


# ---------------------------------------------------------------------------
# 4. _load_task_config merges correctly
# ---------------------------------------------------------------------------

def test_load_task_config():
    from trainers.continual_trainer import _load_task_config
    from utils.config import load_config

    cfg_path = os.path.join(_ROOT, "configs", "continual", "three_task.yaml")
    if not os.path.exists(cfg_path):
        print("SKIP  test_load_task_config (config not found)")
        return

    base_cfg = load_config(cfg_path)
    base_cfg.method = "proxy_fda"
    base_cfg.device = "cpu"
    base_cfg.seed = 42

    task_cfg = _load_task_config("svhn", base_cfg)
    assert task_cfg.dataset == "svhn"
    # training.epochs should come from configs/endtoend/svhn.yaml if it exists
    assert hasattr(task_cfg.training, "epochs")
    assert hasattr(task_cfg.training, "lr")

    print("PASS  test_load_task_config")


# ---------------------------------------------------------------------------
# 5. BWT accumulation logic (unit test, no real model)
# ---------------------------------------------------------------------------

def test_bwt_logic():
    """Test that avg_backward_transfer is computed correctly."""
    # Simulate the loop in ContinualTrainer.train()
    completed_tasks = []
    bwt_store = {}

    # Fake delta_lp values
    fake_dlp = {"svhn": -0.1, "cifar10": -0.2}

    def fake_eval_delta_lp(ds):
        return fake_dlp[ds]

    # After task 1 (svhn): no prior tasks, no BWT
    completed_tasks.append("svhn")

    # After task 2 (cifar10): one prior task → BWT = delta_lp_svhn
    bwt_vals = []
    for prev in completed_tasks:
        dlp = fake_eval_delta_lp(prev)
        if dlp == dlp:  # not NaN
            bwt_vals.append(dlp)
    avg_bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else float("nan")
    assert abs(avg_bwt - (-0.1)) < 1e-9, f"Expected -0.1, got {avg_bwt}"
    bwt_store["cifar10"] = avg_bwt
    completed_tasks.append("cifar10")

    # After task 3 (resisc45): two prior tasks
    bwt_vals = []
    for prev in completed_tasks:
        dlp = fake_eval_delta_lp(prev) if prev in fake_dlp else float("nan")
        if dlp == dlp:
            bwt_vals.append(dlp)
    avg_bwt = sum(bwt_vals) / len(bwt_vals) if bwt_vals else float("nan")
    expected = (-0.1 + -0.2) / 2
    assert abs(avg_bwt - expected) < 1e-9, f"Expected {expected}, got {avg_bwt}"

    print("PASS  test_bwt_logic")


# ---------------------------------------------------------------------------
# 6. NaN skip in BWT
# ---------------------------------------------------------------------------

def test_bwt_nan_skip():
    """NaN delta_lp values should be excluded from BWT average."""
    vals = [-0.1, float("nan"), -0.3]
    valid = [v for v in vals if v == v]  # NaN != NaN
    avg = sum(valid) / len(valid)
    assert abs(avg - (-0.2)) < 1e-9
    print("PASS  test_bwt_nan_skip")


# ---------------------------------------------------------------------------
# 7. train_continual.py --help
# ---------------------------------------------------------------------------

def test_cli_help():
    import subprocess
    result = subprocess.run(
        [sys.executable, os.path.join(_ROOT, "scripts", "train_continual.py"), "--help"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"--help failed: {result.stderr}"
    assert "--sequence" in result.stdout
    assert "--method" in result.stdout
    print("PASS  test_cli_help")


# ---------------------------------------------------------------------------
# 8. ContinualTrainer.__init__ with minimal config (no real data/model load)
# ---------------------------------------------------------------------------

def test_trainer_init_structure():
    """Verify the trainer exposes the expected attributes after construction
    using a patched CLIPVisionWrapper."""
    from types import SimpleNamespace
    import trainers.continual_trainer as ct_mod

    # Patch CLIPVisionWrapper.from_pretrained so no download happens
    original_from_pretrained = None
    try:
        from models import clip_wrapper
        original_from_pretrained = clip_wrapper.CLIPVisionWrapper.from_pretrained

        mock_base = _make_mock_model(feature_dim=64, num_classes=10)

        @classmethod
        def fake_from_pretrained(cls, arch, num_classes=1, pretrained="openai"):
            return mock_base

        clip_wrapper.CLIPVisionWrapper.from_pretrained = fake_from_pretrained

        cfg = SimpleNamespace(
            method="naive",
            device="cpu",
            seed=42,
            model=SimpleNamespace(arch="ViT-B-32", pretrained="openai", name="ViT-B/32"),
            training=SimpleNamespace(
                epochs=1, lr=0.01, momentum=0.9, weight_decay=1e-4,
                lambda_reg=0.1, batch_classes=4, samples_per_class=4,
                hard_mining_pool=16,
            ),
            fda=SimpleNamespace(neighborhood_size_multiplier=2),
            proxy=SimpleNamespace(s=0.4, alpha=5.0),
            evaluation=SimpleNamespace(eval_interval=1, cache_dir="/tmp", compute_l2=False),
            logging=SimpleNamespace(use_wandb=False, log_interval=10),
            data=SimpleNamespace(data_dir="/tmp/data", image_size=224),
        )

        trainer = ct_mod.ContinualTrainer(cfg, task_sequence=["svhn", "cifar10", "resisc45"])

        assert hasattr(trainer, "model_pt")
        assert hasattr(trainer, "model_ft")
        assert hasattr(trainer, "task_sequence")
        assert trainer.task_sequence == ["svhn", "cifar10", "resisc45"]
        assert trainer.method == "naive"
        assert trainer.device == torch.device("cpu")

        # model_pt must be frozen (no grad on any parameter)
        for p in trainer.model_pt.parameters():
            assert not p.requires_grad, "model_pt has requires_grad=True"

        print("PASS  test_trainer_init_structure")

    finally:
        if original_from_pretrained is not None:
            clip_wrapper.CLIPVisionWrapper.from_pretrained = original_from_pretrained


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_resolve_sequence()
    test_sequences_structure()
    test_model_pt_frozen()
    test_load_task_config()
    test_bwt_logic()
    test_bwt_nan_skip()
    test_cli_help()
    test_trainer_init_structure()
    print("\nAll continual trainer smoke tests passed.")
