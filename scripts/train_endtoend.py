"""Entry point for end-to-end fine-tuning experiments (Table 1).

Usage:
  python scripts/train_endtoend.py --config configs/endtoend/eurosat.yaml --method proxy_fda
  python scripts/train_endtoend.py --config configs/endtoend/eurosat.yaml --method fda
  python scripts/train_endtoend.py --config configs/endtoend/eurosat.yaml --method ldifs
  python scripts/train_endtoend.py --config configs/endtoend/eurosat.yaml --method naive
  python scripts/train_endtoend.py --config configs/endtoend/cifar10.yaml --method proxy_fda training.lr=5e-4

Arguments:
  --config   Path to dataset-specific YAML config
  --method   One of: naive, lpft, l2sp, ldifs, fda, proxy_fda
  --device   cuda / cpu / auto (default: auto-detect)
  --seed     Random seed (default: 42)
  --wandb    Enable wandb logging (flag)
  --resume   Path to checkpoint .pt file to resume training from
  --eval_datasets  Comma-separated list of datasets for ΔLP evaluation
                   (default: a sensible subset for Table 1)

  Additional KEY=VALUE positional args are applied as config overrides.
  Examples: training.lr=1e-4  training.epochs=5  training.lambda_reg=0.5

Loads EndToEndTrainer and runs full training + evaluation loop.
"""

import argparse
import os
import sys

# Ensure the project root is on sys.path so that `utils`, `trainers`, etc.
# are importable regardless of where the script is invoked from.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch

from utils.config import load_config

# Default eval datasets for Table 1 (all minus the training dataset)
TABLE1_EVAL_DATASETS = [
    "cars", "cifar10", "cifar100", "dtd", "eurosat",
    "gtsrb", "mnist", "resisc45", "svhn",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end fine-tuning with Proxy-FDA regularization.",
    )
    parser.add_argument(
        "--config", required=True,
        help="Path to dataset YAML config (e.g. configs/endtoend/eurosat.yaml)",
    )
    parser.add_argument(
        "--method", required=True,
        choices=["naive", "lpft", "l2sp", "ldifs", "fda", "proxy_fda"],
        help="Regularization method",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Device: 'cuda', 'cpu', or 'auto' (default: auto-detect)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--wandb", action="store_true", help="Enable wandb logging",
    )
    parser.add_argument(
        "--resume", default=None,
        help="Path to checkpoint .pt to resume from",
    )
    parser.add_argument(
        "--eval_datasets", default=None,
        help="Comma-separated eval datasets (default: all Table 1 minus training set)",
    )
    parser.add_argument(
        "overrides", nargs="*", metavar="KEY=VALUE",
        help="Config overrides, e.g. training.lr=1e-4 training.epochs=5",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Build config ──────────────────────────────────────────────────────
    cfg = load_config(args.config, args.overrides)

    # Inject CLI args into the config namespace
    cfg.method = args.method
    cfg.device = args.device
    cfg.seed = args.seed
    if args.wandb:
        cfg.logging.use_wandb = True

    # ── Determine eval datasets ───────────────────────────────────────────
    if args.eval_datasets:
        eval_datasets = [s.strip() for s in args.eval_datasets.split(",")]
    else:
        # All Table 1 datasets except the one being fine-tuned
        eval_datasets = [d for d in TABLE1_EVAL_DATASETS if d != cfg.dataset]

    # ── Print summary ─────────────────────────────────────────────────────
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )
    print(f"Dataset:   {cfg.dataset}")
    print(f"Method:    {cfg.method}")
    print(f"Device:    {device}")
    print(f"Epochs:    {cfg.training.epochs}")
    print(f"LR:        {cfg.training.lr}")
    print(f"Lambda:    {cfg.training.lambda_reg}")
    print(f"K:         {cfg.fda.neighborhood_size_multiplier * cfg.training.samples_per_class}")
    print(f"Eval on:   {eval_datasets}")
    print()

    # ── Instantiate trainer ───────────────────────────────────────────────
    from trainers.endtoend_trainer import EndToEndTrainer
    trainer = EndToEndTrainer(cfg)

    # ── Run ───────────────────────────────────────────────────────────────
    trainer.train(
        eval_dataset_names=eval_datasets,
        resume_from=args.resume,
    )


if __name__ == "__main__":
    main()
