"""Script for computing Optimal Transport Dataset Distance (OTDD).

Used to generate Figure 3 — tracking OTDD during EuroSAT fine-tuning
to show it correlates better with concept forgetting than L2 distance.

⚠️  SERVER ONLY — expected runtime: 20–60 minutes per checkpoint on H200.
    Do NOT run on MacBook; OT is O(n³) and slow on CPU even with tiny subsamples.

Usage
-----
# Single checkpoint
python scripts/compute_otdd.py \\
    --dataset eurosat \\
    --checkpoint checkpoints/eurosat_proxy_fda_epoch10.pt \\
    --arch ViT-B/32

# All .pt checkpoints in a directory (for Figure 3 trajectory)
python scripts/compute_otdd.py \\
    --dataset eurosat \\
    --checkpoint_dir checkpoints/eurosat_proxy_fda/ \\
    --arch ViT-B/32

Arguments
---------
  --dataset         Dataset the model was fine-tuned on (used to load test data)
  --checkpoint      Single checkpoint file (.pt)
  --checkpoint_dir  Directory of checkpoints — processes all *.pt files
  --arch            CLIP architecture (default: ViT-B/32)
  --pretrained      OpenCLIP weights tag (default: openai)
  --n_samples       Max features per distribution for OT (default: 1000)
  --n_clusters      KMeans clusters per class (default: 10)
  --data_dir        Root data directory (default: ./data)
  --image_size      Input image resolution (default: 224)
  --device          cuda / cpu / auto (default: auto)
  --out_json        Save all OTDD values to this JSON path
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def _load_pretrained(arch: str, pretrained: str, device: torch.device) -> nn.Module:
    from models.clip_wrapper import CLIPVisionWrapper
    model = CLIPVisionWrapper.from_pretrained(arch, num_classes=1, pretrained=pretrained)
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval()


def _load_checkpoint_model(
    ckpt_path: str,
    arch: str,
    pretrained: str,
    device: torch.device,
) -> tuple[nn.Module, int]:
    """Load model from checkpoint.  Returns (model, epoch)."""
    from models.clip_wrapper import CLIPVisionWrapper
    from utils.checkpoint import load_checkpoint

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_state = raw.get("model_state", raw)

    head_weight_key = next(
        (k for k in model_state if "head" in k and "weight" in k), None
    )
    num_classes = model_state[head_weight_key].shape[0] if head_weight_key else 1

    model = CLIPVisionWrapper.from_pretrained(arch, num_classes=num_classes,
                                              pretrained=pretrained)
    epoch, _ = load_checkpoint(ckpt_path, model, map_location="cpu")
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device).eval(), epoch


def _extract_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (features [N, d], labels [N])."""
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
# Core computation
# ---------------------------------------------------------------------------

def compute_otdd_for_checkpoint(
    ckpt_path: str,
    dataset_name: str,
    model_pt: nn.Module,
    arch: str,
    pretrained: str,
    data_dir: str,
    image_size: int,
    device: torch.device,
    n_samples: int,
    n_clusters: int,
) -> Dict:
    """Compute OTDD between pre-trained and fine-tuned feature distributions.

    Extracts test-set features from both models, then calls compute_otdd().

    Returns a dict with keys: checkpoint, epoch, dataset, otdd, l2_distance.
    """
    from datasets.dataset_registry import get_dataset
    from datasets.transforms import get_transforms
    from metrics.otdd import compute_otdd
    from metrics.l2_distance import compute_l2_feature_distance

    print(f"\n{'─'*60}")
    print(f"Checkpoint : {os.path.basename(ckpt_path)}")
    print(f"Dataset    : {dataset_name}")

    # ── Load fine-tuned model ─────────────────────────────────────────────
    model_ft, epoch = _load_checkpoint_model(ckpt_path, arch, pretrained, device)
    print(f"Epoch      : {epoch}")

    # ── Load test data ────────────────────────────────────────────────────
    test_transform = get_transforms("test", arch, image_size)
    try:
        test_ds = get_dataset(
            dataset_name, split="test", root=data_dir,
            transform=test_transform, model_name=arch,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"SKIP — {exc}")
        return {
            "checkpoint": ckpt_path,
            "epoch": epoch,
            "dataset": dataset_name,
            "error": str(exc),
        }

    loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0,
                        pin_memory=(device.type == "cuda"))

    # ── Extract features ──────────────────────────────────────────────────
    print("Extracting pre-trained features ...")
    feats_pt, labs_pt = _extract_features(model_pt, loader, device)

    print("Extracting fine-tuned features ...")
    feats_ft, labs_ft = _extract_features(model_ft, loader, device)

    # ── L2 distance (cheap, compute alongside OTDD) ───────────────────────
    l2 = compute_l2_feature_distance(feats_pt, feats_ft)
    print(f"L2 distance: {l2:.6f}")

    # ── OTDD ─────────────────────────────────────────────────────────────
    print(f"Computing OTDD (n_samples={n_samples}, n_clusters={n_clusters}) ...")
    otdd_val = compute_otdd(
        feats_pt, labs_pt, feats_ft, labs_ft,
        n_clusters=n_clusters, n_samples=n_samples,
    )
    print(f"OTDD       : {otdd_val:.6f}")

    return {
        "checkpoint": ckpt_path,
        "epoch": epoch,
        "dataset": dataset_name,
        "otdd": otdd_val,
        "l2_distance": l2,
    }


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute OTDD between pre-trained and fine-tuned features (server-only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", required=True,
                        help="Dataset name (e.g. eurosat, cifar10)")

    ckpt_group = parser.add_mutually_exclusive_group(required=True)
    ckpt_group.add_argument("--checkpoint", metavar="PATH",
                             help="Single checkpoint file (.pt)")
    ckpt_group.add_argument("--checkpoint_dir", metavar="DIR",
                             help="Directory of checkpoints (processes all *.pt files)")

    parser.add_argument("--arch", default="ViT-B/32",
                        help="CLIP architecture (default: ViT-B/32)")
    parser.add_argument("--pretrained", default="openai",
                        help="OpenCLIP weights tag (default: openai)")
    parser.add_argument("--n_samples", type=int, default=1000,
                        help="Max features per distribution for OT (default: 1000)")
    parser.add_argument("--n_clusters", type=int, default=10,
                        help="KMeans clusters per class (default: 10)")
    parser.add_argument("--data_dir", default="./data",
                        help="Root data directory (default: ./data)")
    parser.add_argument("--image_size", type=int, default=224,
                        help="Input image resolution (default: 224)")
    parser.add_argument("--device", default="auto",
                        help="cuda / cpu / auto (default: auto)")
    parser.add_argument("--out_json", default=None,
                        help="Save OTDD results to this JSON path")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    device = _resolve_device(args.device)
    if device.type == "cpu":
        print(
            "WARNING: Running OTDD on CPU is very slow (O(n³) OT solve). "
            "Consider using --device cuda on the server, or reducing --n_samples."
        )

    print(f"Architecture : {args.arch}")
    print(f"Dataset      : {args.dataset}")
    print(f"Device       : {device}")
    print(f"n_samples    : {args.n_samples}")
    print(f"n_clusters   : {args.n_clusters}")

    print("\nLoading pre-trained model ...")
    model_pt = _load_pretrained(args.arch, args.pretrained, device)

    # ── Collect checkpoint paths ──────────────────────────────────────────
    if args.checkpoint:
        ckpt_paths = [args.checkpoint]
    else:
        ckpt_paths = sorted(
            os.path.join(args.checkpoint_dir, f)
            for f in os.listdir(args.checkpoint_dir)
            if f.endswith(".pt")
        )
        if not ckpt_paths:
            raise SystemExit(
                f"No .pt files found in {args.checkpoint_dir}"
            )
        print(f"\nFound {len(ckpt_paths)} checkpoint(s) in {args.checkpoint_dir}")

    # ── Compute OTDD for each checkpoint ─────────────────────────────────
    all_results: List[Dict] = []
    kwargs = dict(
        dataset_name=args.dataset,
        model_pt=model_pt,
        arch=args.arch,
        pretrained=args.pretrained,
        data_dir=args.data_dir,
        image_size=args.image_size,
        device=device,
        n_samples=args.n_samples,
        n_clusters=args.n_clusters,
    )
    for ckpt_path in ckpt_paths:
        result = compute_otdd_for_checkpoint(ckpt_path, **kwargs)
        all_results.append(result)

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"{'Checkpoint':<40} {'Epoch':>6} {'OTDD':>12} {'L2':>12}")
    print("-" * 72)
    for r in all_results:
        if "error" in r:
            print(f"{os.path.basename(r['checkpoint']):<40}  [error]")
        else:
            print(
                f"{os.path.basename(r['checkpoint']):<40} "
                f"{r['epoch']:>6d} "
                f"{r['otdd']:>12.6f} "
                f"{r['l2_distance']:>12.6f}"
            )
    print()

    # ── Save JSON ─────────────────────────────────────────────────────────
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved → {args.out_json}")


if __name__ == "__main__":
    main()
