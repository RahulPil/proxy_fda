# Proxy-FDA: Proxy-based Feature Distribution Alignment

Regularization method for fine-tuning vision foundation models without concept forgetting (ICML 2025). Paper: `2505_24088v1.pdf` in project root.

## Core Idea

When fine-tuning a pre-trained model (e.g., CLIP) on a downstream task, the model "forgets" pre-trained concepts. Proxy-FDA prevents this by aligning local neighborhood structures of pre-trained and fine-tuned feature distributions using nearest neighbor graphs and learned synthetic proxies.

## Repo Structure

```
proxy-fda/
├── configs/                  # YAML configs per experiment
├── datasets/                 # Data loading, transforms, batch sampling
├── models/                   # CLIP/DINOv2/MAE wrappers, prompt learners
├── losses/                   # FDA loss, proxy generator, Proxy-FDA loss, baselines
├── metrics/                  # ΔLP, OTDD, L2 distance
├── trainers/                 # End-to-end, few-shot, continual trainers
├── utils/                    # kNN, hard class mining, logging, checkpoints
├── scripts/                  # CLI entry points
└── docs/                     # Detailed implementation specs per phase
```

## Implementation Phases

Build in this order. **Read the relevant doc in `docs/` before starting each phase.**

| Phase | What | Spec File | Depends On |
|-------|------|-----------|------------|
| 0 | Conda env + skeleton | `docs/phase0-setup.md` | Nothing |
| 1 | Datasets + transforms + batch sampler | `docs/phase1-data.md` | Phase 0 |
| 2 | Model wrappers + linear heads | `docs/phase2-models.md` | Phase 0 |
| 3 | kNN utility + FDA loss | `docs/phase3-fda.md` | Phase 2 |
| 4 | Proxy generator + proxy learning + integrated loss | `docs/phase4-proxy-fda.md` | Phase 3 |
| 5 | Hard class mining + baselines | `docs/phase5-mining-baselines.md` | Phases 3-4 |
| 6 | Trainers + evaluation + scripts | `docs/phase6-training.md` | All above |
| 7 | Prompt learners (for Table 2) | `docs/phase7-prompts.md` | Phase 6 |

## Shared Hyperparameters (quick reference)

```
Batch: m=16 classes, n=4 samples/class, B=64
kNN: K=2n=8 default, sweep {n, 2n, 3n, 4n} per dataset
FDA: tau_init=log(10), b_init=-10, both LEARNABLE
Proxy: s=0.4, alpha=5.0, epsilon=1e-8, ~23.6k params
Optimizer: SGD momentum=0.9, weight_decay=1e-4, cosine LR
```

## Hardware Split

- **MacBook (Claude Code)**: Write all code, run shape/logic tests with mock models + random tensors
- **H200 Server**: `git pull` → `bash setup_server.sh` → run real training and evaluation
- **Debug cycle**: If server run fails → fix on laptop with Claude Code → push → pull → rerun

## Device-Agnostic Code Rule

ALL code must work on both CPU (laptop) and CUDA (server) without changes. Never hardcode `cuda`. Use:
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
Every script should accept `--device` flag defaulting to auto-detect. Tensors created inside modules must respect the device of their input tensors (use `x.device`, not a global).

## Key Invariants (check these if something breaks)

1. Pre-trained model is ALWAYS frozen — never gets gradients
2. kNN graph is computed on PRE-TRAINED features, transferred to fine-tuned space
3. FDA loss: w_ij > 0 for neighbors (pull together), w_ij < 0 for non-neighbors (push apart)
4. Proxy generator trains ONLINE jointly with the main model
5. tau and b are LEARNABLE parameters shared between FDA and proxy learning losses
