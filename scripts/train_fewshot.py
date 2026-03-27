"""Entry point for few-shot prompt tuning experiments (Table 2).

Usage:
  python scripts/train_fewshot.py --config configs/fewshot/base_to_new.yaml \
      --prompt_method coop --regularization proxy_fda --dataset cifar10

  python scripts/train_fewshot.py --config configs/fewshot/base_to_new.yaml \
      --prompt_method coop --regularization none --shots 16 --seed 1

  # Run all 3 seeds (default):
  python scripts/train_fewshot.py --config configs/fewshot/base_to_new.yaml \
      --prompt_method coop --regularization proxy_fda --dataset eurosat

Arguments:
  --config          Path to few-shot YAML config
  --prompt_method   One of: coop (more coming)
  --regularization  One of: none, fda, proxy_fda
  --shots           K shots per class (default: 16)
  --dataset         Override config dataset
  --device          cuda / cpu / auto (default: auto-detect)
  --seed            Single seed (overrides multi-seed); omit for 3-seed average
  --wandb           Enable wandb logging (flag)

  Additional KEY=VALUE positional args are applied as config overrides.
"""

import argparse
import os
import sys

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Few-shot prompt tuning with optional Proxy-FDA.",
    )
    parser.add_argument(
        "--config", required=True,
        help="Path to few-shot YAML config",
    )
    parser.add_argument(
        "--prompt_method", required=True,
        choices=["coop", "cocoop", "vpt", "maple", "promptsrc"],
        help="Prompt learning method",
    )
    parser.add_argument(
        "--regularization", default="none",
        choices=["none", "fda", "proxy_fda"],
        help="Regularization method (default: none)",
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Override dataset from config",
    )
    parser.add_argument(
        "--shots", type=int, default=None,
        help="K shots per class (default: from config)",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Device: 'cuda', 'cpu', or 'auto'",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Single seed (omit to run 3-seed average)",
    )
    parser.add_argument(
        "--wandb", action="store_true",
        help="Enable wandb logging",
    )
    parser.add_argument(
        "overrides", nargs="*", metavar="KEY=VALUE",
        help="Config overrides, e.g. coop.lr=1e-3  proxy_fda.lambda_reg=0.5",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Build config ──────────────────────────────────────────────────────
    cfg = load_config(args.config, args.overrides)

    cfg.prompt_method = args.prompt_method
    cfg.regularization = args.regularization
    cfg.device = args.device

    if args.dataset:
        cfg.dataset = args.dataset
    if args.shots:
        cfg.fewshot.shots = args.shots
    if args.wandb:
        cfg.logging.use_wandb = True

    # Seeds
    if args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = list(range(1, cfg.fewshot.n_seeds + 1))

    # ── Print summary ─────────────────────────────────────────────────────
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )
    method_cfg = getattr(cfg, args.prompt_method)
    print(f"Dataset:        {cfg.dataset}")
    print(f"Prompt method:  {cfg.prompt_method}")
    print(f"Regularization: {cfg.regularization}")
    print(f"Device:         {device}")
    print(f"Shots:          {cfg.fewshot.shots}")
    print(f"Epochs:         {method_cfg.epochs}")
    print(f"LR:             {method_cfg.lr}")
    print(f"Context len:    {method_cfg.prompt_length}")
    print(f"Seeds:          {seeds}")
    if cfg.regularization != "none":
        print(f"Lambda:         {cfg.proxy_fda.lambda_reg}")
    print()

    # ── Train ─────────────────────────────────────────────────────────────
    from trainers.fewshot_trainer import FewShotTrainer
    trainer = FewShotTrainer(cfg)
    results = trainer.train(dataset_name=cfg.dataset, seeds=seeds)

    # ── Final report ──────────────────────────────────────────────────────
    print(f"\nFinal results ({cfg.dataset} / {cfg.prompt_method} / "
          f"{cfg.regularization}):")
    print(f"  ABase = {results['a_base']:.4f}")
    print(f"  ANew  = {results['a_new']:.4f}")
    print(f"  ΔNew  = {results['delta_new']:+.4f}")
    print(f"  AH    = {results['a_h']:.4f}")


if __name__ == "__main__":
    main()
