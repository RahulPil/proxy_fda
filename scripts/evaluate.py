"""Standalone evaluation script for Proxy-FDA checkpoints.

Computes ALP, ΔLP, L2 feature distance, and optionally OTDD for one or two
checkpoints across a set of evaluation datasets.

Usage
-----
# Evaluate a fine-tuned checkpoint on all standard datasets
python scripts/evaluate.py \\
    --checkpoint checkpoints/eurosat_proxy_fda.pt \\
    --arch ViT-B/32 --eval_datasets all

# Cache pre-trained ALP baselines (run once per model arch)
python scripts/evaluate.py \\
    --model pretrained --arch ViT-B/32 --eval_datasets all --cache_alp

# Compare two checkpoints side-by-side
python scripts/evaluate.py \\
    --checkpoint1 ckpt_fda.pt --checkpoint2 ckpt_proxy_fda.pt \\
    --arch ViT-B/32 --eval_datasets eurosat dtd mnist

# Also compute L2 distance (OTDD is separate; see compute_otdd.py)
python scripts/evaluate.py \\
    --checkpoint checkpoints/eurosat_proxy_fda.pt \\
    --arch ViT-B/32 --eval_datasets all --compute_l2

Arguments
---------
  --checkpoint    Path to a .pt checkpoint produced by train_endtoend.py
  --checkpoint1   First checkpoint for comparison mode
  --checkpoint2   Second checkpoint for comparison mode
  --model         "pretrained" to evaluate the unmodified pre-trained model
  --arch          CLIP architecture, e.g. ViT-B/32 (default: ViT-B/32)
  --pretrained    OpenCLIP pretrained weights tag (default: openai)
  --eval_datasets Dataset names or "all" (default: all)
  --data_dir      Root data directory (default: ./data)
  --cache_dir     ALP cache directory (default: ./results/cache)
  --cache_alp     Save computed ALP values to cache (flag)
  --compute_l2    Compute mean L2 feature distance (flag)
  --lp_epochs     Linear probe training epochs (default: 100)
  --device        cuda / cpu / auto (default: auto)
  --out_csv       Save results table to this CSV path
  --image_size    Input image resolution (default: 224)
"""

import argparse
import csv
import os
import sys
from typing import Dict, List, Optional, Tuple

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Dataset catalogue
# ---------------------------------------------------------------------------

ALL_DATASETS: List[str] = [
    "cifar10", "cifar100", "svhn", "gtsrb", "eurosat",
    "resisc45", "dtd", "mnist", "stanford_cars",
]


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (features [N, d], labels [N]) from a DataLoader under no_grad."""
    feats, labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            imgs = batch[0].to(device)
            out = model(imgs, return_features=True)
            f = out[0] if isinstance(out, (tuple, list)) else out
            feats.append(f.cpu())
            labels.append(batch[1].cpu())
    return torch.cat(feats, 0), torch.cat(labels, 0)


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------

def _load_pretrained(arch: str, pretrained: str, device: torch.device) -> nn.Module:
    """Return a frozen CLIPVisionWrapper from pre-trained weights."""
    from models.clip_wrapper import CLIPVisionWrapper
    model = CLIPVisionWrapper.from_pretrained(arch, num_classes=1, pretrained=pretrained)
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def _load_checkpoint_model(
    ckpt_path: str,
    arch: str,
    pretrained: str,
    device: torch.device,
) -> Tuple[nn.Module, int, Dict]:
    """Load a CLIPVisionWrapper from a checkpoint.

    Infers num_classes from the head weight shape stored in the checkpoint.
    Returns (model, epoch, metrics).
    """
    from models.clip_wrapper import CLIPVisionWrapper
    from utils.checkpoint import load_checkpoint

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_state = raw.get("model_state", raw)

    head_weight_key = next(
        (k for k in model_state if "head" in k and "weight" in k), None
    )
    num_classes = (
        model_state[head_weight_key].shape[0] if head_weight_key else 1
    )

    model = CLIPVisionWrapper.from_pretrained(arch, num_classes=num_classes,
                                              pretrained=pretrained)
    epoch, metrics = load_checkpoint(ckpt_path, model, map_location="cpu")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, epoch, metrics


# ---------------------------------------------------------------------------
# Per-dataset evaluation
# ---------------------------------------------------------------------------

def _eval_dataset(
    dataset_name: str,
    *,
    model_ft: nn.Module,
    model_pt: nn.Module,
    arch: str,
    data_dir: str,
    image_size: int,
    feature_dim: int,
    device: torch.device,
    cache_dir: str,
    cache_alp: bool,
    compute_l2: bool,
    lp_epochs: int,
) -> Dict[str, float]:
    """Compute all metrics for one dataset.  Returns a dict of metric values."""
    from datasets.dataset_registry import get_dataset
    from datasets.transforms import get_transforms
    from metrics.forgetting import (
        compute_alp, load_cached_alp, save_cached_alp,
    )

    test_transform = get_transforms("test", arch, image_size)

    try:
        train_ds = get_dataset(
            dataset_name, split="train", root=data_dir,
            transform=test_transform, model_name=arch,
        )
        test_ds = get_dataset(
            dataset_name, split="test", root=data_dir,
            transform=test_transform, model_name=arch,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"  [{dataset_name}] SKIP — {exc}")
        return {"error": str(exc)}

    num_classes = train_ds.num_classes
    row: Dict[str, float] = {}

    # ── ALP pre-trained (cache-aware) ─────────────────────────────────────
    alp_pt: Optional[float] = load_cached_alp(cache_dir, arch, dataset_name)
    if alp_pt is None:
        print(f"  [{dataset_name}] computing ALP_pt ...")
        alp_pt = compute_alp(
            model_pt, train_ds, test_ds,
            feature_dim, num_classes, device, epochs=lp_epochs,
        )
        if cache_alp:
            save_cached_alp(alp_pt, cache_dir, arch, dataset_name)
            print(f"  [{dataset_name}] cached  ALP_pt={alp_pt:.4f}")
        else:
            print(f"  [{dataset_name}] ALP_pt={alp_pt:.4f}")
    else:
        print(f"  [{dataset_name}] ALP_pt={alp_pt:.4f}  (from cache)")
    row["alp_pt"] = alp_pt

    # ── ALP fine-tuned + ΔLP ──────────────────────────────────────────────
    is_pretrained_eval = (model_ft is model_pt)
    if not is_pretrained_eval:
        print(f"  [{dataset_name}] computing ALP_ft ...")
        alp_ft = compute_alp(
            model_ft, train_ds, test_ds,
            feature_dim, num_classes, device, epochs=lp_epochs,
        )
        row["alp_ft"] = alp_ft
        row["delta_lp"] = alp_ft - alp_pt
        print(f"  [{dataset_name}] ALP_ft={alp_ft:.4f}  ΔLP={row['delta_lp']:+.4f}")

    # ── L2 feature distance ───────────────────────────────────────────────
    if compute_l2 and not is_pretrained_eval:
        from metrics.l2_distance import compute_l2_feature_distance
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False,
                                 num_workers=0, pin_memory=(device.type == "cuda"))
        feats_pt, _ = _extract_features(model_pt, test_loader, device)
        feats_ft, _ = _extract_features(model_ft, test_loader, device)
        l2 = compute_l2_feature_distance(feats_pt, feats_ft)
        row["l2_distance"] = l2
        print(f"  [{dataset_name}] L2={l2:.6f}")

    return row


# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------

_METRIC_KEYS = ["alp_pt", "alp_ft", "delta_lp", "l2_distance"]
_HEADER_MAP = {
    "alp_pt":     "ALP_pt",
    "alp_ft":     "ALP_ft",
    "delta_lp":   "ΔLP",
    "l2_distance": "L2",
}


def _print_table(results: Dict[str, Dict], label: str = "") -> None:
    present = [k for k in _METRIC_KEYS
               if any(k in v for v in results.values())]
    col_w = max((len(ds) for ds in results), default=10) + 2
    val_w = 10
    sep = "-" * (col_w + val_w * len(present))

    if label:
        print(f"\n{label}")
    print(sep)
    print(f"{'Dataset':<{col_w}}" + "".join(
        f"{_HEADER_MAP[k]:>{val_w}}" for k in present
    ))
    print(sep)

    for ds, row in results.items():
        if "error" in row:
            print(f"{ds:<{col_w}}  [skipped]")
            continue
        line = f"{ds:<{col_w}}"
        for k in present:
            if k in row:
                v = row[k]
                line += f"{v:+{val_w}.4f}" if k == "delta_lp" else f"{v:{val_w}.4f}"
            else:
                line += f"{'—':>{val_w}}"
        print(line)

    print(sep)
    dlp_vals = [v["delta_lp"] for v in results.values()
                if "delta_lp" in v and "error" not in v]
    if dlp_vals:
        avg = sum(dlp_vals) / len(dlp_vals)
        print(f"{'Avg ΔLP':<{col_w}}{avg:+{val_w}.4f}")
    print()


def _save_csv(results: Dict[str, Dict], csv_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    all_keys = ["dataset"] + _METRIC_KEYS + ["error"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        for ds, row in results.items():
            writer.writerow({"dataset": ds, **row})
    print(f"Saved → {csv_path}")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Proxy-FDA checkpoints (ALP, ΔLP, L2).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    src = parser.add_mutually_exclusive_group()
    src.add_argument("--checkpoint", metavar="PATH",
                     help="Single checkpoint to evaluate")
    src.add_argument("--model", choices=["pretrained"],
                     help="Evaluate the unmodified pre-trained model")

    parser.add_argument("--checkpoint1", metavar="PATH",
                        help="First checkpoint for comparison mode")
    parser.add_argument("--checkpoint2", metavar="PATH",
                        help="Second checkpoint for comparison mode")

    parser.add_argument("--arch", default="ViT-B/32",
                        help="CLIP architecture (default: ViT-B/32)")
    parser.add_argument("--pretrained", default="openai",
                        help="OpenCLIP weights tag (default: openai)")
    parser.add_argument("--eval_datasets", nargs="+", default=["all"], metavar="DS",
                        help="Dataset names or 'all' (default: all)")
    parser.add_argument("--data_dir", default="./data",
                        help="Root data directory (default: ./data)")
    parser.add_argument("--cache_dir", default="./results/cache",
                        help="ALP cache directory (default: ./results/cache)")
    parser.add_argument("--out_csv", default=None,
                        help="Save results table to this CSV path")
    parser.add_argument("--cache_alp", action="store_true",
                        help="Write computed ALP_pt values to cache")
    parser.add_argument("--compute_l2", action="store_true",
                        help="Compute mean L2 feature distance")
    parser.add_argument("--lp_epochs", type=int, default=100,
                        help="Linear probe training epochs (default: 100)")
    parser.add_argument("--image_size", type=int, default=224,
                        help="Input image resolution (default: 224)")
    parser.add_argument("--device", default="auto",
                        help="cuda / cpu / auto (default: auto)")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _resolve_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def _resolve_datasets(names: List[str]) -> List[str]:
    if names == ["all"] or "all" in names:
        return ALL_DATASETS
    return names


def main() -> None:
    args = parse_args()

    compare_mode = args.checkpoint1 is not None or args.checkpoint2 is not None
    single_mode = args.checkpoint is not None or args.model is not None

    if compare_mode and single_mode:
        raise SystemExit(
            "error: use --checkpoint/--model OR --checkpoint1/--checkpoint2, not both"
        )
    if compare_mode and (args.checkpoint1 is None or args.checkpoint2 is None):
        raise SystemExit("error: --checkpoint1 and --checkpoint2 must both be provided")
    if not compare_mode and not single_mode:
        raise SystemExit(
            "error: provide --checkpoint, --model pretrained, "
            "or --checkpoint1/--checkpoint2"
        )

    device = _resolve_device(args.device)
    datasets = _resolve_datasets(args.eval_datasets)

    from models.clip_wrapper import CLIP_FEATURE_DIMS
    feature_dim = CLIP_FEATURE_DIMS.get(args.arch, 512)

    print(f"Architecture:  {args.arch}  (feature_dim={feature_dim})")
    print(f"Device:        {device}")
    print(f"Eval datasets: {datasets}")
    print()

    # ── Load models ────────────────────────────────────────────────────────
    print("Loading pre-trained model ...")
    model_pt = _load_pretrained(args.arch, args.pretrained, device)

    eval_kwargs = dict(
        model_pt=model_pt,
        arch=args.arch,
        data_dir=args.data_dir,
        image_size=args.image_size,
        feature_dim=feature_dim,
        device=device,
        cache_dir=args.cache_dir,
        cache_alp=args.cache_alp,
        compute_l2=args.compute_l2,
        lp_epochs=args.lp_epochs,
    )

    if compare_mode:
        print(f"Loading checkpoint1: {args.checkpoint1}")
        model_ft1, epoch1, _ = _load_checkpoint_model(
            args.checkpoint1, args.arch, args.pretrained, device)
        print(f"Loading checkpoint2: {args.checkpoint2}")
        model_ft2, epoch2, _ = _load_checkpoint_model(
            args.checkpoint2, args.arch, args.pretrained, device)
        print()

        label1 = f"{os.path.basename(args.checkpoint1)}  (epoch {epoch1})"
        label2 = f"{os.path.basename(args.checkpoint2)}  (epoch {epoch2})"

        print(f"{'='*60}\nCheckpoint 1: {label1}\n{'='*60}")
        results1 = {ds: _eval_dataset(ds, model_ft=model_ft1, **eval_kwargs)
                    for ds in datasets}

        print(f"{'='*60}\nCheckpoint 2: {label2}\n{'='*60}")
        results2 = {ds: _eval_dataset(ds, model_ft=model_ft2, **eval_kwargs)
                    for ds in datasets}

        _print_table(results1, label=f"Checkpoint 1: {label1}")
        _print_table(results2, label=f"Checkpoint 2: {label2}")

        if args.out_csv:
            base, ext = os.path.splitext(args.out_csv)
            _save_csv(results1, f"{base}_ckpt1{ext or '.csv'}")
            _save_csv(results2, f"{base}_ckpt2{ext or '.csv'}")

    elif args.model == "pretrained":
        label = f"Pre-trained {args.arch} (no fine-tuning)"
        print(f"{'='*60}\n{label}\n{'='*60}")
        results = {ds: _eval_dataset(ds, model_ft=model_pt, **eval_kwargs)
                   for ds in datasets}
        _print_table(results, label=label)
        if args.out_csv:
            _save_csv(results, args.out_csv)

    else:
        print(f"Loading checkpoint: {args.checkpoint}")
        model_ft, epoch, ckpt_metrics = _load_checkpoint_model(
            args.checkpoint, args.arch, args.pretrained, device)
        print(f"  epoch={epoch}")
        if ckpt_metrics:
            print("  saved metrics: " + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in ckpt_metrics.items()
            ))
        print()

        label = f"{os.path.basename(args.checkpoint)}  (epoch {epoch})"
        print(f"{'='*60}\n{label}\n{'='*60}")
        results = {ds: _eval_dataset(ds, model_ft=model_ft, **eval_kwargs)
                   for ds in datasets}
        _print_table(results, label=label)
        if args.out_csv:
            _save_csv(results, args.out_csv)


if __name__ == "__main__":
    main()
