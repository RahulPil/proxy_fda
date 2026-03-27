"""Entry point for continual fine-tuning experiments (Table 3).

Usage:
  python scripts/train_continual.py --config configs/continual/three_task.yaml \
      --method proxy_fda --sequence svhn_cifar10_resisc45

  python scripts/train_continual.py --config configs/continual/three_task.yaml \
      --method proxy_fda --sequence 0    # 0/1/2 shorthand for the three sequences

  python scripts/train_continual.py --config configs/continual/three_task.yaml \
      --method fda --sequence svhn_cifar100_resisc45 --device cpu

Arguments:
  --config    Path to continual YAML config
  --sequence  Sequence name or integer index 0/1/2:
                0 or svhn_cifar10_resisc45
                1 or svhn_cifar100_resisc45
                2 or svhn_cars_resisc45
  --method    One of: naive, lpft, l2sp, ldifs, fda, proxy_fda
  --device    cuda / cpu / auto (default: auto-detect)
  --seed      Random seed (default: 42)
  --wandb     Enable wandb logging (flag)

  Additional KEY=VALUE positional args override config values.
  Example: training.lambda_reg=0.5  training.epochs=5
"""

import argparse
import os
import sys
from typing import List, Tuple

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
from utils.config import load_config

# Named sequences — matches keys in configs/continual/three_task.yaml
SEQUENCES = {
    "svhn_cifar10_resisc45":  ["svhn", "cifar10",  "resisc45"],
    "svhn_cifar100_resisc45": ["svhn", "cifar100", "resisc45"],
    "svhn_cars_resisc45":     ["svhn", "cars",     "resisc45"],
}
SEQUENCE_INDEX = list(SEQUENCES.keys())  # 0, 1, 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continual fine-tuning with optional Proxy-FDA.",
    )
    parser.add_argument(
        "--config", required=True,
        help="Path to continual YAML config",
    )
    parser.add_argument(
        "--sequence", required=True,
        help="Sequence name (svhn_cifar10_resisc45, ...) or integer index 0/1/2",
    )
    parser.add_argument(
        "--method", required=True,
        choices=["naive", "lpft", "l2sp", "ldifs", "fda", "proxy_fda"],
        help="Regularization method",
    )
    parser.add_argument(
        "--device", default="auto",
        help="Device: 'cuda', 'cpu', or 'auto'",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument(
        "overrides", nargs="*", metavar="KEY=VALUE",
        help="Config overrides, e.g. training.lambda_reg=0.5",
    )
    return parser.parse_args()


def resolve_sequence(seq_arg: str) -> Tuple[str, List[str]]:
    """Return (sequence_key, [dataset, ...]) from a name or integer string."""
    # Integer shorthand
    if seq_arg.isdigit():
        idx = int(seq_arg)
        if idx < 0 or idx >= len(SEQUENCE_INDEX):
            raise ValueError(
                f"Sequence index {idx} out of range. Choose 0, 1, or 2."
            )
        key = SEQUENCE_INDEX[idx]
        return key, SEQUENCES[key]
    # Named
    if seq_arg not in SEQUENCES:
        raise ValueError(
            f"Unknown sequence {seq_arg!r}. "
            f"Choose from: {list(SEQUENCES.keys())} or 0/1/2."
        )
    return seq_arg, SEQUENCES[seq_arg]


def main() -> None:
    args = parse_args()

    # ── Resolve sequence ─────────────────────────────────────────────────
    seq_key, task_sequence = resolve_sequence(args.sequence)

    # ── Config ───────────────────────────────────────────────────────────
    cfg = load_config(args.config, args.overrides)
    cfg.method = args.method
    cfg.device = args.device
    cfg.seed = args.seed
    if args.wandb:
        cfg.logging.use_wandb = True

    # Inject required defaults that the continual config doesn't carry
    # (they live in default.yaml, already merged by load_config)

    # ── Print summary ─────────────────────────────────────────────────────
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )
    print(f"Sequence:  {seq_key}")
    print(f"Tasks:     {' → '.join(task_sequence)}")
    print(f"Method:    {cfg.method}")
    print(f"Device:    {device}")
    print(f"Seed:      {cfg.seed}")
    print(f"Lambda:    {cfg.training.lambda_reg}")
    print()

    # ── Run ───────────────────────────────────────────────────────────────
    from trainers.continual_trainer import ContinualTrainer
    trainer = ContinualTrainer(cfg, task_sequence=task_sequence)
    trainer.train()


if __name__ == "__main__":
    main()
