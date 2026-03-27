"""Continual fine-tuning trainer for sequential task learning (Table 3).

Fine-tunes on a sequence of datasets one task at a time while measuring
how much the model forgets previous tasks (ΔLP).

Key invariant: the pre-trained reference model (model_pt) is created ONCE
from the original weights and stays frozen for the entire sequence.
Proxy-FDA always regularises toward the original representations, not the
previous task's model.

Task sequences (paper Table 3):
  0: SVHN → CIFAR-10  → RESISC45
  1: SVHN → CIFAR-100 → RESISC45
  2: SVHN → Cars      → RESISC45

After each task the trainer reports:
  - ft_acc_<task>     : direct accuracy with the trained head on that task
  - delta_lp_<task>   : ΔLP on every *previously trained* task (forgetting)
  - delta_lp_<holdout>: ΔLP on up to 6 holdout datasets (general forgetting)
  - avg_backward_transfer: average ΔLP across all previous tasks (BWT)

Design notes
------------
ContinualTrainer owns model_pt and model_ft.  For each task it:
  1. Reinitialises the classification head (LP probe on frozen model_pt).
  2. Creates a fresh loss module (ProxyFDA / L2SP / LDIFS / None).
  3. Creates a fresh optimizer + cosine scheduler over model_ft + loss params.
  4. Runs the same training loop as EndToEndTrainer.train_epoch().
  5. Evaluates, saves a per-task checkpoint, then passes model_ft state to
     the next task — the encoder is NOT reset between tasks.
"""

import copy
import os
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.batch_sampler import ClassBalancedBatchSampler
from datasets.dataset_registry import get_dataset
from datasets.transforms import get_transforms
from losses.baselines import L2SP, LDIFS
from losses.proxy_fda_loss import ProxyFDALoss
from metrics.forgetting import compute_alp, compute_delta_lp
from models.clip_wrapper import CLIPVisionWrapper, CLIP_FEATURE_DIMS
from models.linear_head import train_linear_probe
from utils.checkpoint import save_checkpoint
from utils.hard_class_mining import HardClassMiner
from utils.logging_utils import MetricsTracker

VALID_METHODS = {"naive", "lpft", "l2sp", "ldifs", "fda", "proxy_fda"}

# Holdout datasets used to measure general forgetting (not in any sequence)
_DEFAULT_HOLDOUTS = ["dtd", "eurosat", "mnist", "gtsrb", "cifar10", "cifar100"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_task_config(
    dataset_name: str,
    base_cfg: SimpleNamespace,
) -> SimpleNamespace:
    """Merge the per-dataset endtoend config on top of *base_cfg*.

    Per-task epochs and lr come from configs/endtoend/<dataset>.yaml.
    All other settings (proxy, fda, training.*) come from *base_cfg*.
    """
    from utils.config import load_config

    task_yaml = os.path.join(
        os.path.dirname(__file__), "..", "configs", "endtoend",
        f"{dataset_name}.yaml",
    )
    task_yaml = os.path.normpath(task_yaml)
    if os.path.exists(task_yaml):
        task_cfg = load_config(task_yaml)
        # Pull task-specific training overrides into base_cfg
        merged = copy.deepcopy(base_cfg)
        merged.dataset = dataset_name
        # Override epochs and lr from the task config
        if hasattr(task_cfg.training, "epochs"):
            merged.training.epochs = task_cfg.training.epochs
        if hasattr(task_cfg.training, "lr"):
            merged.training.lr = task_cfg.training.lr
        return merged
    else:
        # No per-task config: use defaults, just swap the dataset name
        merged = copy.deepcopy(base_cfg)
        merged.dataset = dataset_name
        return merged


# ---------------------------------------------------------------------------
# ContinualTrainer
# ---------------------------------------------------------------------------

class ContinualTrainer:
    """Sequential multi-task continual fine-tuning.

    Args:
        config: SimpleNamespace from load_config().  Must include:
            config.method       — one of VALID_METHODS
            config.device / config.seed
            config.model.{arch, pretrained}
            config.training.{epochs, lr, momentum, weight_decay, lambda_reg,
                              batch_classes, samples_per_class, hard_mining_pool}
            config.fda.neighborhood_size_multiplier
            config.proxy.{s, alpha}
            config.evaluation.{eval_interval, cache_dir, compute_l2}
            config.logging.{use_wandb, log_interval}
            config.data.{data_dir, image_size}

        task_sequence: ordered list of dataset names for the continual sequence.
        holdout_datasets: datasets used for general forgetting evaluation.
    """

    def __init__(
        self,
        config: SimpleNamespace,
        task_sequence: List[str],
        holdout_datasets: Optional[List[str]] = None,
    ):
        self.cfg = config
        self.method = config.method
        if self.method not in VALID_METHODS:
            raise ValueError(f"Unknown method {self.method!r}. Choose from {VALID_METHODS}")

        self.task_sequence = task_sequence
        self.holdout_datasets = holdout_datasets or [
            ds for ds in _DEFAULT_HOLDOUTS if ds not in task_sequence
        ]

        # Device
        device_str = getattr(config, "device", "auto")
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        seed = getattr(config, "seed", 42)
        torch.manual_seed(seed)
        self.seed = seed

        self.feature_dim = CLIP_FEATURE_DIMS.get(config.model.arch, 512)

        # ── Build the ONE frozen pre-trained reference model ──────────────
        # model_pt is created here and NEVER modified for the entire sequence.
        print(f"Loading pre-trained CLIP {config.model.arch} ...")
        _base = CLIPVisionWrapper.from_pretrained(
            config.model.arch, num_classes=1,  # head replaced per task
            pretrained=config.model.pretrained,
        )
        self.model_pt: CLIPVisionWrapper = _base.get_frozen_copy().to(self.device)

        # model_ft starts as a fresh trainable copy; encoder weights carry
        # across tasks, only head + optimizer are reset per task.
        self.model_ft: CLIPVisionWrapper = copy.deepcopy(_base).to(self.device)

        # ── Per-task results accumulator ─────────────────────────────────
        # Maps task_name → metrics dict (populated after each task)
        self.task_results: Dict[str, Dict[str, float]] = {}

        # ── Shared logger ─────────────────────────────────────────────────
        seq_tag = "_".join(task_sequence)
        self.log_dir = os.path.join("results", f"continual_{seq_tag}_{self.method}")
        self.tracker = MetricsTracker(
            experiment_name=f"continual_{seq_tag}_{self.method}",
            log_dir=self.log_dir,
            use_wandb=config.logging.use_wandb,
        )
        self.global_step = 0

    # ------------------------------------------------------------------
    # Per-task setup helpers
    # ------------------------------------------------------------------

    def _build_head(self, task_cfg: SimpleNamespace, train_dataset) -> nn.Module:
        """Build and return the classification head for one task."""
        num_classes = train_dataset.num_classes
        if self.method == "naive":
            from models.linear_head import ZeroShotHead
            import open_clip
            clip_model, _, _ = open_clip.create_model_and_transforms(
                task_cfg.model.arch, pretrained=task_cfg.model.pretrained,
            )
            tokenizer = open_clip.get_tokenizer(task_cfg.model.arch)
            return ZeroShotHead(
                train_dataset.class_names, clip_model, tokenizer, device=self.device,
            ).to(self.device)
        else:
            print(f"  Training linear probe ({task_cfg.dataset}) ...")
            lp_loader = DataLoader(
                train_dataset, batch_size=256, shuffle=True, num_workers=0,
                pin_memory=(self.device.type == "cuda"),
            )
            return train_linear_probe(
                self.model_pt, lp_loader,
                self.feature_dim, num_classes,
                epochs=100, lr=0.1, device=self.device,
            ).to(self.device)

    def _build_loss(self, task_cfg: SimpleNamespace) -> Optional[nn.Module]:
        """Build and return the regularization loss module for one task."""
        n = task_cfg.training.samples_per_class
        K = task_cfg.fda.neighborhood_size_multiplier * n
        B = task_cfg.training.batch_classes * n
        if self.method == "proxy_fda":
            return ProxyFDALoss(
                feature_dim=self.feature_dim, K=K, batch_size=B,
                s=task_cfg.proxy.s, alpha=task_cfg.proxy.alpha, fda_only=False,
            ).to(self.device)
        elif self.method == "fda":
            return ProxyFDALoss(
                feature_dim=self.feature_dim, K=K, batch_size=B, fda_only=True,
            ).to(self.device)
        elif self.method == "l2sp":
            return L2SP()
        elif self.method == "ldifs":
            return LDIFS()
        return None

    def _build_optimizer(
        self,
        task_cfg: SimpleNamespace,
        loss_fn: Optional[nn.Module],
    ) -> torch.optim.SGD:
        """Build optimizer over model_ft + loss module params."""
        param_groups = [{"params": list(self.model_ft.trainable_parameters())}]
        if loss_fn is not None and isinstance(loss_fn, nn.Module):
            loss_params = [p for p in loss_fn.parameters() if p.requires_grad]
            if loss_params:
                param_groups.append({"params": loss_params})
        return torch.optim.SGD(
            param_groups,
            lr=task_cfg.training.lr,
            momentum=task_cfg.training.momentum,
            weight_decay=task_cfg.training.weight_decay,
        )

    # ------------------------------------------------------------------
    # Per-task training loop
    # ------------------------------------------------------------------

    def _train_task(
        self,
        task_idx: int,
        task_cfg: SimpleNamespace,
    ) -> Dict[str, float]:
        """Fine-tune model_ft on a single task.  Returns per-epoch avg metrics."""
        dataset_name = task_cfg.dataset
        model_name = task_cfg.model.name
        data_dir = task_cfg.data.data_dir
        n = task_cfg.training.samples_per_class
        m = task_cfg.training.batch_classes
        K = task_cfg.fda.neighborhood_size_multiplier * n

        train_dataset = get_dataset(
            dataset_name, split="train", root=data_dir,
            transform=get_transforms("train", model_name, task_cfg.data.image_size),
            model_name=model_name,
        )
        num_classes = train_dataset.num_classes

        # ── Head ──────────────────────────────────────────────────────────
        head = self._build_head(task_cfg, train_dataset)
        self.model_ft.set_head(head)

        # ── Loss, optimizer, scheduler ────────────────────────────────────
        loss_fn = self._build_loss(task_cfg)
        optimizer = self._build_optimizer(task_cfg, loss_fn)
        epochs = task_cfg.training.epochs
        sampler = ClassBalancedBatchSampler(
            train_dataset.labels, m=m, n=n, seed=self.seed + task_idx,
        )
        total_steps = epochs * len(sampler)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps, 1), eta_min=0.0,
        )
        dataloader = DataLoader(
            train_dataset, batch_sampler=sampler, num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        # ── Hard class miner (FDA methods only) ───────────────────────────
        miner: Optional[HardClassMiner] = None
        if self.method in ("fda", "proxy_fda"):
            miner = HardClassMiner(
                self.model_pt, self.model_ft, train_dataset,
                m=m, n=n, C=task_cfg.training.hard_mining_pool,
                device=self.device,
            )

        lambda_reg = task_cfg.training.lambda_reg
        log_interval = task_cfg.logging.log_interval

        epoch_avg: Dict[str, float] = {"task_loss": 0.0, "reg_loss": 0.0}

        for epoch in range(epochs):
            # Re-mine hard classes
            if miner is not None:
                hard_classes = miner.mine()
                sampler.update_class_indices(hard_classes)

            self.model_ft.train()
            self.model_pt.eval()

            step_losses: Dict[str, list] = {"task_loss": [], "reg_loss": []}

            for batch in dataloader:
                images = batch[0].to(self.device)
                labels = batch[1].to(self.device)

                with torch.no_grad():
                    features_pt = self.model_pt(images, return_features=True)[0]

                features_ft, logits_ft = self.model_ft(images, return_features=True)

                task_loss = F.cross_entropy(logits_ft, labels)

                reg_loss: torch.Tensor
                if self.method in ("proxy_fda", "fda"):
                    reg_loss, reg_metrics = loss_fn(features_pt, features_ft)
                elif self.method == "ldifs":
                    reg_loss = loss_fn(features_ft=features_ft, features_pt=features_pt)
                elif self.method == "l2sp":
                    reg_loss = loss_fn(self.model_ft, self.model_pt)
                else:
                    reg_loss = torch.tensor(0.0, device=self.device)

                total_loss = task_loss + lambda_reg * reg_loss

                optimizer.zero_grad()
                total_loss.backward()
                all_params = []
                for pg in optimizer.param_groups:
                    all_params.extend(pg["params"])
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()

                step_losses["task_loss"].append(task_loss.item())
                step_losses["reg_loss"].append(
                    reg_loss.item() if torch.is_tensor(reg_loss) else float(reg_loss)
                )

                self.global_step += 1
                if self.global_step % log_interval == 0:
                    log_row = {
                        "task": task_idx,
                        "task_loss": task_loss.item(),
                        "reg_loss": step_losses["reg_loss"][-1],
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                    if isinstance(loss_fn, ProxyFDALoss):
                        log_row["tau"] = loss_fn.fda_loss.tau.item()
                        log_row["b"] = loss_fn.fda_loss.b.item()
                    self.tracker.log_metrics(self.global_step, log_row)

            epoch_avg["task_loss"] = (
                sum(step_losses["task_loss"]) / max(len(step_losses["task_loss"]), 1)
            )
            epoch_avg["reg_loss"] = (
                sum(step_losses["reg_loss"]) / max(len(step_losses["reg_loss"]), 1)
            )
            print(
                f"  [{dataset_name}] epoch {epoch+1}/{epochs}  "
                f"task_loss={epoch_avg['task_loss']:.4f}  "
                f"reg_loss={epoch_avg['reg_loss']:.4f}"
            )

        # ── Save per-task checkpoint ──────────────────────────────────────
        ckpt_dir = os.path.join(self.log_dir, "checkpoints")
        save_checkpoint(
            self.model_ft, optimizer,
            epoch=epochs - 1,
            metrics=epoch_avg,
            filepath=os.path.join(ckpt_dir, f"after_task{task_idx}_{dataset_name}.pt"),
            proxy_fda_loss=loss_fn if isinstance(loss_fn, nn.Module) else None,
        )

        return epoch_avg

    # ------------------------------------------------------------------
    # Per-task evaluation
    # ------------------------------------------------------------------

    def _eval_direct_acc(self, dataset_name: str, task_cfg: SimpleNamespace) -> float:
        """Top-1 accuracy on the test set using the current head (direct eval)."""
        test_ds = get_dataset(
            dataset_name, split="test", root=task_cfg.data.data_dir,
            transform=get_transforms("test", task_cfg.model.name, task_cfg.data.image_size),
            model_name=task_cfg.model.name,
        )
        loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0,
                            pin_memory=(self.device.type == "cuda"))
        self.model_ft.eval()
        correct = total = 0
        with torch.no_grad():
            for batch in loader:
                imgs, lbls = batch[0].to(self.device), batch[1]
                _, logits = self.model_ft(imgs, return_features=True)
                preds = logits.argmax(dim=1).cpu()
                correct += (preds == lbls).sum().item()
                total += lbls.shape[0]
        return correct / total if total > 0 else 0.0

    def _eval_delta_lp(
        self, dataset_name: str, task_cfg: SimpleNamespace,
    ) -> float:
        """Compute ΔLP on *dataset_name* (ALP probe, not the direct head)."""
        model_name = task_cfg.model.name
        data_dir = task_cfg.data.data_dir
        test_transform = get_transforms("test", model_name, task_cfg.data.image_size)
        try:
            train_ds = get_dataset(
                dataset_name, split="train", root=data_dir,
                transform=test_transform, model_name=model_name,
            )
            test_ds = get_dataset(
                dataset_name, split="test", root=data_dir,
                transform=test_transform, model_name=model_name,
            )
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"  Skipping ΔLP for {dataset_name}: {exc}")
            return float("nan")

        return compute_delta_lp(
            self.model_ft, self.model_pt,
            train_ds, test_ds,
            self.feature_dim, train_ds.num_classes,
            self.device,
            cache_dir=self.cfg.evaluation.cache_dir,
            model_name=self.cfg.model.arch,
            dataset_name=dataset_name,
        )

    # ------------------------------------------------------------------
    # Main sequential training loop
    # ------------------------------------------------------------------

    def train(self) -> Dict[str, Dict[str, float]]:
        """Run the full continual learning sequence.

        For each task:
          1. Merge per-dataset config with base config
          2. Fine-tune model_ft (encoder carries from previous task)
          3. Evaluate:
             a. Direct accuracy on current task test set (with trained head)
             b. ΔLP on all prior tasks (linear-probe forgetting)
             c. ΔLP on holdout datasets
          4. Log metrics and save checkpoint

        Returns:
            Dict mapping task_name → results dict for each task.
        """
        print(f"\nContinual sequence: {' → '.join(self.task_sequence)}")
        print(f"Method: {self.method}  |  Device: {self.device}\n")

        completed_tasks: List[str] = []

        for task_idx, dataset_name in enumerate(self.task_sequence):
            print(f"\n{'='*60}")
            print(f"TASK {task_idx+1}/{len(self.task_sequence)}: {dataset_name.upper()}")
            print(f"{'='*60}")

            # ── Per-task config (merges base config + endtoend/dataset.yaml) ─
            task_cfg = _load_task_config(dataset_name, self.cfg)
            task_cfg.method = self.method

            # ── Train ─────────────────────────────────────────────────────
            train_metrics = self._train_task(task_idx, task_cfg)

            # ── Evaluate: direct accuracy on current task ─────────────────
            print(f"\n  Evaluating task {task_idx+1} ({dataset_name}) ...")
            ft_acc = self._eval_direct_acc(dataset_name, task_cfg)
            print(f"  ft_acc_{dataset_name} = {ft_acc:.4f}")

            results: Dict[str, float] = {
                **train_metrics,
                f"ft_acc_{dataset_name}": ft_acc,
            }

            # ── Evaluate: ΔLP on all prior tasks (backward transfer) ──────
            bwt_vals: List[float] = []
            for prev_ds in completed_tasks:
                print(f"  Computing ΔLP on prior task: {prev_ds} ...")
                dlp = self._eval_delta_lp(prev_ds, task_cfg)
                results[f"delta_lp_{prev_ds}"] = dlp
                if not (dlp != dlp):  # skip NaN
                    bwt_vals.append(dlp)
                print(f"  delta_lp_{prev_ds} = {dlp:+.4f}")

            if bwt_vals:
                results["avg_backward_transfer"] = sum(bwt_vals) / len(bwt_vals)
                print(f"  avg_backward_transfer = {results['avg_backward_transfer']:+.4f}")

            # ── Evaluate: ΔLP on holdout datasets ─────────────────────────
            for holdout in self.holdout_datasets:
                print(f"  Computing ΔLP on holdout: {holdout} ...")
                dlp = self._eval_delta_lp(holdout, task_cfg)
                results[f"delta_lp_{holdout}"] = dlp
                print(f"  delta_lp_{holdout} = {dlp:+.4f}")

            # ── Log and store ─────────────────────────────────────────────
            self.tracker.log_eval(self.global_step, {
                f"task{task_idx+1}_{k}": v for k, v in results.items()
            })
            self.task_results[dataset_name] = results
            completed_tasks.append(dataset_name)

        # ── Final summary ─────────────────────────────────────────────────
        self._print_summary()
        self.tracker.close()
        return self.task_results

    def _print_summary(self) -> None:
        print(f"\n{'='*60}")
        print("CONTINUAL LEARNING SUMMARY")
        print(f"Sequence: {' → '.join(self.task_sequence)}")
        print(f"Method: {self.method}")
        print(f"{'='*60}")
        for task_name, results in self.task_results.items():
            acc_key = f"ft_acc_{task_name}"
            bwt_key = "avg_backward_transfer"
            acc = results.get(acc_key, float("nan"))
            bwt = results.get(bwt_key, float("nan"))
            bwt_str = f"{bwt:+.4f}" if bwt == bwt else "N/A"
            print(f"  {task_name:20s}  ft_acc={acc:.4f}  BWT={bwt_str}")
        print()
