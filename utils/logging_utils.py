"""Metrics tracking and logging utilities.

MetricsTracker:
  - Tracks train loss, task loss, FDA loss, proxy loss per step/epoch
  - Computes running averages with configurable window size
  - Logs to wandb when available; always prints to stdout and appends to CSV
  - Saves all tracked metrics to JSON or CSV via save_metrics()

Supports logging:
  - Scalar metrics (loss, accuracy, ΔLP, L2 distance, OTDD)
  - Per-dataset ΔLP tables
  - Learning rate schedule values
  - Proxy generator parameter norms (τ and b values)
"""

import csv
import json
import os
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional

# wandb is optional — graceful fallback when not installed / not logged in
try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


class MetricsTracker:
    """Tracks, logs, and persists training metrics.

    Args:
        experiment_name: Human-readable run name (used for console prefix and
                         wandb run name).
        log_dir:         Directory where metrics.csv and metrics.json are saved.
        use_wandb:       Whether to attempt wandb logging (default True).
        window:          Rolling-average window size for console summaries.
    """

    KNOWN_KEYS = {
        "task_loss", "fda_loss", "proxy_loss", "total_loss",
        "alp", "delta_lp", "l2_dist", "otdd",
        "lr", "tau", "b",
    }

    def __init__(
        self,
        experiment_name: str = "run",
        log_dir: str = "results",
        use_wandb: bool = True,
        window: int = 50,
    ):
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        self.use_wandb = use_wandb and _WANDB_AVAILABLE
        self.window = window

        os.makedirs(log_dir, exist_ok=True)
        self._csv_path  = os.path.join(log_dir, "metrics.csv")
        self._json_path = os.path.join(log_dir, "metrics.json")

        # step → {key: value}  (full history for save_metrics)
        self._history: List[Dict[str, Any]] = []

        # per-key deque for rolling averages
        self._recent: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window))

        # CSV writer — opened in append mode so resuming runs don't clobber old rows
        self._csv_file = open(self._csv_path, "a", newline="")
        self._csv_writer: Optional[csv.DictWriter] = None
        self._csv_header_written = os.path.getsize(self._csv_path) > 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_metrics(self, step: int, metrics: Dict[str, Any]) -> None:
        """Log a dict of scalar metrics at a given step.

        Args:
            step:    Global training step (or epoch number for epoch-level logs).
            metrics: Flat dict of metric_name → float value.
                     Any keys are accepted; KNOWN_KEYS are handled specially
                     for console formatting.
        """
        row = {"step": step, **metrics}
        self._history.append(row)

        # Update rolling averages
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                self._recent[k].append(float(v))

        # Console
        self._print(step, metrics)

        # CSV
        self._write_csv(row)

        # wandb
        if self.use_wandb and wandb.run is not None:
            wandb.log({**metrics, "step": step}, step=step)

    def log_eval(self, step: int, metrics: Dict[str, Any]) -> None:
        """Convenience wrapper for epoch-level evaluation metrics.

        Identical to log_metrics but prefixes keys with 'eval/' when sending
        to wandb so they appear on a separate chart panel.
        """
        self.log_metrics(step, metrics)
        if self.use_wandb and wandb.run is not None:
            eval_metrics = {f"eval/{k}": v for k, v in metrics.items()
                            if k != "step"}
            wandb.log(eval_metrics, step=step)

    def average(self, key: str) -> Optional[float]:
        """Return the rolling average for *key*, or None if no data yet."""
        q = self._recent.get(key)
        if not q:
            return None
        return sum(q) / len(q)

    def save_metrics(self, filepath: Optional[str] = None) -> None:
        """Flush all tracked metrics to a JSON file.

        Args:
            filepath: Override destination.  Defaults to log_dir/metrics.json.
        """
        path = filepath or self._json_path
        with open(path, "w") as f:
            json.dump({"experiment": self.experiment_name,
                       "history": self._history}, f, indent=2)

    def close(self) -> None:
        """Flush CSV and save JSON.  Call at end of training."""
        self._csv_file.flush()
        self._csv_file.close()
        self.save_metrics()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _print(self, step: int, metrics: Dict[str, Any]) -> None:
        parts = [f"[{self.experiment_name}] step={step}"]
        # Print known keys first in a fixed order, then any extras
        ordered = [k for k in ("total_loss", "task_loss", "fda_loss",
                                "proxy_loss", "alp", "delta_lp",
                                "l2_dist", "otdd", "lr", "tau", "b")
                   if k in metrics]
        extras = [k for k in metrics if k not in ordered]
        for k in ordered + extras:
            v = metrics[k]
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
        print("  ".join(parts))

    def _write_csv(self, row: Dict[str, Any]) -> None:
        if self._csv_writer is None or not self._csv_header_written:
            fieldnames = list(row.keys())
            self._csv_writer = csv.DictWriter(
                self._csv_file, fieldnames=fieldnames, extrasaction="ignore"
            )
            if not self._csv_header_written:
                self._csv_writer.writeheader()
                self._csv_header_written = True
        self._csv_writer.writerow(row)
        self._csv_file.flush()
