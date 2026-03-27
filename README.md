# Proxy-FDA: Proxy-based Feature Distribution Alignment for Fine-tuning Vision Foundation Models without Forgetting

Implementation of Proxy-FDA (ICML 2025) — a feature-space regularization method that preserves pre-trained knowledge during fine-tuning by aligning local neighborhood structures using nearest neighbor graphs and learned synthetic proxies.

**Paper:** [arXiv:2505.24088](https://arxiv.org/abs/2505.24088)

## Setup

### Environment (GPU server)

```bash
# Clone and enter the repo
git clone <repo-url> && cd proxy_fda

# Automated setup (creates conda env, installs PyTorch+CUDA, verifies GPU)
bash setup_server.sh

# Or manually:
conda create -n proxy-fda python=3.10 -y
conda activate proxy-fda
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Environment (MacBook / CPU-only)

```bash
conda create -n proxy-fda python=3.10 -y
conda activate proxy-fda
pip install torch torchvision
pip install -r requirements.txt
```

### Data

```bash
# Auto-download datasets (CIFAR-10/100, MNIST, SVHN, DTD, EuroSAT, etc.)
python scripts/download_data.py --all

# Print instructions for manual-download datasets (ImageNet, RESISC45, etc.)
python scripts/download_data.py --instructions
```

Datasets go in `./data/` by default. Set `--data_dir` on any script to override.

**Auto-download:** cifar10, cifar100, mnist, svhn, dtd, eurosat, gtsrb, flowers102, food101, caltech101, oxford_pets, fgvc_aircraft, sun397

**Manual download required:**
- **ImageNet** (ILSVRC2012): https://image-net.org/ -> `data/imagenet/{train,val}/`
- **RESISC45**: NWPU-RESISC45 via OneDrive -> `data/resisc45/`
- **UCF101**: https://www.crcv.ucf.edu/data/UCF101.php -> `data/ucf101/`
- **StanfordCars**: May require manual download -> `data/stanford_cars/`

## Quick Start

```bash
# Fine-tune CLIP ViT-B/32 on EuroSAT with Proxy-FDA regularization
python scripts/train_endtoend.py \
    --config configs/endtoend/eurosat.yaml \
    --method proxy_fda

# Same dataset, naive fine-tuning (no regularization)
python scripts/train_endtoend.py \
    --config configs/endtoend/eurosat.yaml \
    --method naive
```

## Reproducing Paper Results

### Master Run Script

The simplest way to reproduce all results:

```bash
# Table 1: End-to-end fine-tuning (10 datasets x 6 methods = 60 runs)
python scripts/run_experiments.py --experiment table1 --gpu_ids 0,1,2,3

# Table 2: Few-shot prompt tuning (5 methods x 2 reg x 11 datasets = 110 runs)
python scripts/run_experiments.py --experiment table2 --gpu_ids 0,1,2,3

# Table 3: Continual learning (3 sequences x 6 methods = 18 runs)
python scripts/run_experiments.py --experiment table3 --gpu_ids 0

# Figure 3: Training dynamics on EuroSAT (6 methods)
python scripts/run_experiments.py --experiment figure3 --gpu_ids 0

# Run everything
python scripts/run_experiments.py --experiment all --gpu_ids 0,1,2,3
```

The runner automatically:
- Distributes runs across GPUs in parallel
- Skips completed runs on resume (`--no_resume` to force re-run)
- Logs stdout per run to `results/<experiment>/<run_id>/stdout.log`
- Generates LaTeX summary tables in `results/<experiment>_summary/`
- Estimates remaining time from completed runs

Use `--dry_run` to preview commands without executing, or `--collect_only` to re-generate tables from existing results.

### Individual Experiments

#### Table 1: End-to-End Fine-tuning

Fine-tune CLIP ViT-B/32 end-to-end on each of 10 classification datasets. Evaluate concept forgetting via linear probe accuracy (ALP) and its change (DeltaLP) on other datasets.

```bash
# Single run
python scripts/train_endtoend.py \
    --config configs/endtoend/eurosat.yaml \
    --method proxy_fda \
    --seed 42

# Methods: naive, lpft, l2sp, ldifs, fda, proxy_fda
# Datasets: cars, cifar10, cifar100, dtd, eurosat, gtsrb, mnist, resisc45, svhn, imagenet
```

| Config | Dataset | Epochs | LR |
|--------|---------|--------|----|
| `configs/endtoend/cifar10.yaml` | CIFAR-10 | 10 | 1e-3 |
| `configs/endtoend/cifar100.yaml` | CIFAR-100 | 10 | 1e-3 |
| `configs/endtoend/eurosat.yaml` | EuroSAT | 10 | 1e-3 |
| `configs/endtoend/cars.yaml` | Stanford Cars | 30 | 1e-3 |
| `configs/endtoend/dtd.yaml` | DTD | 30 | 1e-3 |
| `configs/endtoend/gtsrb.yaml` | GTSRB | 10 | 1e-3 |
| `configs/endtoend/mnist.yaml` | MNIST | 5 | 1e-3 |
| `configs/endtoend/resisc45.yaml` | RESISC45 | 15 | 1e-3 |
| `configs/endtoend/svhn.yaml` | SVHN | 10 | 1e-3 |
| `configs/endtoend/imagenet.yaml` | ImageNet | 10 | 1e-4 |

**Expected results (paper Table 1, Proxy-FDA):**

| Dataset | ALP | DeltaLP |
|---------|----:|--------:|
| Cars | 84.69 | +1.26 |
| CIFAR-10 | 97.61 | +1.63 |
| CIFAR-100 | 88.33 | +1.51 |
| DTD | 77.28 | +1.19 |
| EuroSAT | 98.63 | +1.74 |
| GTSRB | 97.79 | +1.69 |
| MNIST | 99.49 | +2.81 |
| RESISC45 | 95.63 | +1.43 |
| SVHN | 96.65 | +0.92 |
| ImageNet | 82.16 | +1.22 |
| **Mean** | **91.82** | **+1.54** |

#### Table 2: Few-shot Prompt Tuning (Base-to-New)

Prompt-tune CLIP ViT-B/16 with 16 shots per class. Classes split 50/50 into base (train) and new (test-only). Results averaged over 3 seeds.

```bash
# CoOp with Proxy-FDA on EuroSAT
python scripts/train_fewshot.py \
    --config configs/fewshot/base_to_new.yaml \
    --prompt_method coop \
    --regularization proxy_fda \
    --dataset eurosat

# CoOp without regularization
python scripts/train_fewshot.py \
    --config configs/fewshot/base_to_new.yaml \
    --prompt_method coop \
    --regularization none \
    --dataset eurosat

# Prompt methods: coop, cocoop, vpt, maple, promptsrc
# Regularization: none, fda, proxy_fda
```

**Expected results (paper Table 2, averaged over 11 datasets):**

| Method | +Proxy-FDA | ABase | ANew | DeltaNew | AH |
|--------|:---:|------:|-----:|---------:|---:|
| CoOp | no | 82.69 | 63.22 | -10.99 | 71.66 |
| CoOp | yes | 83.16 | 73.67 | -0.55 | 78.13 |
| CoCoOp | no | 80.47 | 71.69 | -2.53 | 75.83 |
| CoCoOp | yes | 80.36 | 76.44 | +2.22 | 78.35 |
| VPT | no | 81.61 | 69.61 | -4.61 | 75.14 |
| VPT | yes | 81.55 | 73.89 | -0.33 | 77.53 |
| MaPLe | no | 82.28 | 75.14 | +0.92 | 78.55 |
| MaPLe | yes | 82.74 | 77.13 | +2.91 | 79.84 |
| PromptSRC | no | 84.26 | 76.10 | +1.88 | 79.97 |
| PromptSRC | yes | 84.47 | 77.45 | +3.23 | 80.81 |

#### Table 3: Continual Fine-tuning

Fine-tune through a sequence of 3 tasks. The pre-trained model is frozen once; the encoder carries state across tasks. Evaluate backward transfer (DeltaLP on prior tasks) and forgetting on 6 holdout datasets.

```bash
# Sequence 0: SVHN -> CIFAR-10 -> RESISC45
python scripts/train_continual.py \
    --config configs/continual/three_task.yaml \
    --method proxy_fda \
    --sequence 0

# Sequences: 0 (svhn_cifar10_resisc45), 1 (svhn_cifar100_resisc45), 2 (svhn_cars_resisc45)
# Methods: naive, lpft, l2sp, ldifs, fda, proxy_fda
```

#### Figure 3: Training Dynamics

Track DeltaLP, L2 distance, and OTDD during EuroSAT fine-tuning to show Proxy-FDA preserves neighborhood structure.

```bash
# Run all 6 methods on EuroSAT
python scripts/run_experiments.py --experiment figure3 --gpu_ids 0

# For OTDD computation (slow, ~20-60 min per checkpoint):
python scripts/compute_otdd.py \
    --dataset eurosat \
    --checkpoint_dir results/figure3/ \
    --out_json results/figure3_otdd.json
```

### Evaluation

```bash
# Evaluate a checkpoint on all datasets
python scripts/evaluate.py \
    --checkpoint checkpoints/eurosat_proxy_fda.pt \
    --arch ViT-B/32 \
    --eval_datasets all

# Cache pre-trained ALP baselines (run once)
python scripts/evaluate.py \
    --model pretrained --arch ViT-B/32 \
    --eval_datasets all --cache_alp

# Compare two checkpoints side by side
python scripts/evaluate.py \
    --checkpoint1 ckpt_fda.pt \
    --checkpoint2 ckpt_proxy_fda.pt \
    --eval_datasets all --compute_l2
```

## Project Structure

```
proxy_fda/
├── configs/
│   ├── default.yaml                 # Shared hyperparameters
│   ├── endtoend/                    # Per-dataset configs (Table 1)
│   │   ├── cifar10.yaml
│   │   ├── eurosat.yaml
│   │   └── ...
│   ├── fewshot/
│   │   └── base_to_new.yaml        # Table 2 config
│   └── continual/
│       └── three_task.yaml          # Table 3 config
├── datasets/
│   ├── dataset_registry.py          # Unified dataset loading
│   ├── transforms.py                # CLIP-compatible transforms
│   └── batch_sampler.py             # Class-balanced sampling
├── models/
│   ├── clip_wrapper.py              # CLIPVisionWrapper (encoder + head)
│   ├── linear_head.py               # LinearHead, ZeroShotHead, LP init
│   └── prompt_learners.py           # CoOp, CoCoOp, VPT, MaPLe, PromptSRC
├── losses/
│   ├── fda_loss.py                  # Feature Distribution Alignment (Eq. 2)
│   ├── proxy_generator.py           # Instance-wise proxy generation
│   ├── proxy_learning_loss.py       # Proxy learning objective (Eq. 3-4)
│   ├── proxy_fda_loss.py            # Integrated Proxy-FDA loss (Eq. 5)
│   └── baselines.py                 # L2SP, LDIFS, WiSE-FT
├── metrics/
│   ├── forgetting.py                # ALP, DeltaLP computation + caching
│   ├── l2_distance.py               # Mean L2 feature distance
│   └── otdd.py                      # Optimal Transport Dataset Distance
├── trainers/
│   ├── endtoend_trainer.py          # Table 1 trainer
│   ├── fewshot_trainer.py           # Table 2 trainer
│   └── continual_trainer.py         # Table 3 trainer
├── utils/
│   ├── knn.py                       # kNN graph construction
│   ├── hard_class_mining.py         # Greedy hard class selection
│   ├── config.py                    # YAML config loading + merging
│   ├── checkpoint.py                # Save/load checkpoints
│   └── logging_utils.py             # MetricsTracker (CSV, wandb, console)
├── scripts/
│   ├── run_experiments.py           # Master runner (all tables)
│   ├── train_endtoend.py            # Table 1 CLI
│   ├── train_fewshot.py             # Table 2 CLI
│   ├── train_continual.py           # Table 3 CLI
│   ├── evaluate.py                  # Standalone evaluation
│   ├── compute_otdd.py              # OTDD computation (server-only)
│   └── download_data.py             # Dataset download utility
├── tests/                           # Smoke tests
├── docs/                            # Implementation specs per phase
├── requirements.txt
├── setup_server.sh
└── CLAUDE.md                        # Developer instructions
```

## Method Overview

### FDA (Feature Distribution Alignment)

During fine-tuning, compute kNN graphs on pre-trained features and transfer neighbor indices to the fine-tuned space. The FDA loss pulls neighbors together and pushes non-neighbors apart using a SigLIP-style sigmoid loss with learnable temperature (tau) and bias (b).

### Proxy-FDA

Extends FDA with a lightweight proxy generator (~23.6k params) that synthesizes informative features both inside and outside each sample's neighborhood. This increases data diversity for the FDA loss without requiring external data.

### Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| m | 16 | Classes per batch |
| n | 4 | Samples per class (B = m*n = 64) |
| K | 2n = 8 | kNN neighborhood size |
| s | 0.4 | Proxy ratio |
| alpha | 5.0 | Variance loss weight |
| tau | log(10) | Learnable temperature (init) |
| b | -10.0 | Learnable bias (init) |
| lambda | 1.0 | Regularization weight (tune per dataset) |

## Hardware Requirements

- **Training (Table 1, 3):** 1 GPU with >=16GB VRAM (A100/H200 recommended)
- **Training (Table 2):** 1 GPU per run; parallelizes well across 4 GPUs
- **OTDD computation:** Server-only, 20-60 min per checkpoint
- **Code development/testing:** CPU-only MacBook (all code is device-agnostic)

## Citation

```bibtex
@inproceedings{huang2025proxyfda,
  title={Proxy-FDA: Proxy-based Feature Distribution Alignment for Fine-tuning Vision Foundation Models without Forgetting},
  author={Huang, Chen and Seto, Skyler and Pouransari, Hadi and Farajtabar, Mehrdad and Vemulapalli, Raviteja and Faghri, Fartash and Tuzel, Oncel and Theobald, Barry-John and Susskind, Josh},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2025}
}
```

## License

This is a research implementation. See the paper for details.
