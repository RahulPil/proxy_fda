"""Checkpoint saving and loading utilities.

save_checkpoint(model, optimizer, proxy_generator, epoch, metrics, filepath):
  Saves model state_dict, optimizer state, epoch, and metrics to filepath.
  State includes the fine-tuned model, proxy generator (if any), and the
  learnable tau/b from FDALoss (they live inside the loss module).

load_checkpoint(filepath, model, optimizer=None, proxy_generator=None):
  Restores model weights (and optionally optimizer state) from checkpoint.
  Returns (epoch, metrics) for resuming runs.

Checkpoint naming convention:
  checkpoints/{dataset}_{method}_epoch{N}.pt
  checkpoints/{dataset}_{method}_best.pt  ← saved when val accuracy improves

Pre-trained ALP cache:
  results/cache/alp_{model_arch}_{dataset}.json
  Stored separately from training checkpoints; never overwritten.
"""

import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, Any],
    filepath: str,
    proxy_fda_loss: Optional[nn.Module] = None,
    hard_class_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a training checkpoint.

    Args:
        model:             Fine-tuned model (encoder + head).
        optimizer:         Optimizer (SGD).  State is saved for resuming.
        epoch:             Current epoch number (0-indexed).
        metrics:           Dict of latest metrics (logged alongside weights).
        filepath:          Destination .pt file.  Parent directory is created
                           if it does not exist.
        proxy_fda_loss:    ProxyFDALoss module (or None).  Its state_dict
                           captures the proxy generator weights AND the
                           learnable tau / b parameters from FDALoss.
        hard_class_state:  Optional dict with hard-mining state — e.g.
                           {"selected_classes": [...]} — for reproducible
                           resumption.  Pass None if not used.
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    state: Dict[str, Any] = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "metrics": metrics,
    }

    if proxy_fda_loss is not None:
        # Captures: proxy_generator weights, fda_loss.tau, fda_loss.b
        state["proxy_fda_loss_state"] = proxy_fda_loss.state_dict()

    if hard_class_state is not None:
        state["hard_class_state"] = hard_class_state

    torch.save(state, filepath)


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    proxy_fda_loss: Optional[nn.Module] = None,
    map_location: Optional[Any] = None,
) -> Tuple[int, Dict[str, Any]]:
    """Load a checkpoint and restore model (and optionally optimizer) state.

    Args:
        filepath:       Path to a .pt checkpoint written by save_checkpoint.
        model:          Model whose weights will be replaced in-place.
        optimizer:      If provided, optimizer state is also restored.
        proxy_fda_loss: If provided, proxy generator and tau/b are restored.
        map_location:   Passed directly to torch.load.  Use 'cpu' when loading
                        a GPU checkpoint on a machine without CUDA.

    Returns:
        (epoch, metrics) — the epoch at which the checkpoint was saved and the
        metrics dict stored alongside it.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    state = torch.load(filepath, map_location=map_location, weights_only=False)

    model.load_state_dict(state["model_state"])

    if optimizer is not None and "optimizer_state" in state:
        optimizer.load_state_dict(state["optimizer_state"])

    if proxy_fda_loss is not None and "proxy_fda_loss_state" in state:
        proxy_fda_loss.load_state_dict(state["proxy_fda_loss_state"])

    epoch   = state.get("epoch", 0)
    metrics = state.get("metrics", {})
    return epoch, metrics
