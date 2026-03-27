"""End-to-end fine-tuning trainer with Proxy-FDA regularization.

Maintains TWO copies of the model:
  - model_pt: frozen pre-trained model (never updated, reference for FDA)
  - model_ft: fine-tuned model (trained with task + Proxy-FDA loss)

Training loop per epoch:
  1. Sample hard-mined batch (m=16 classes, n=4 samples via HardClassMiner)
  2. Forward pass through BOTH models simultaneously
  3. Compute cross-entropy task loss (model_ft logits vs. labels)
  4. Compute Proxy-FDA loss (or FDA-only, or baseline regularization)
  5. Total loss = task_loss + λ * proxy_fda_loss
  6. Backprop → update model_ft + proxy generator + τ, b

Optimizer: SGD, momentum=0.9, weight_decay=1e-4, cosine LR schedule.
LP initialization is used for all methods except naive (zero-shot init).

Evaluation at checkpoints (eval_interval epochs):
  - ALP on current dataset test set
  - ΔLP averaged over all OTHER datasets
  - Optionally: L2 distance and OTDD (expensive, off by default)

Supported methods: naive, lpft, l2sp, ldifs, fda, proxy_fda.
Also supports WiSE-FT weight-space ensembling as post-hoc step.
"""

import os
from types import SimpleNamespace
from typing import Dict, List, Optional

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
from metrics.l2_distance import compute_l2_feature_distance
from models.clip_wrapper import CLIPVisionWrapper, CLIP_FEATURE_DIMS
from models.linear_head import train_linear_probe
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.hard_class_mining import HardClassMiner, RandomClassMiner
from utils.logging_utils import MetricsTracker

VALID_METHODS = {"naive", "lpft", "l2sp", "ldifs", "fda", "proxy_fda"}


class EndToEndTrainer:
    """End-to-end fine-tuning with optional Proxy-FDA regularization.

    Supported methods: 'naive', 'lpft', 'l2sp', 'ldifs', 'fda', 'proxy_fda'

    Args:
        config: SimpleNamespace from load_config().  Must have at minimum:
            config.method       — one of VALID_METHODS
            config.device       — 'cpu', 'cuda', or 'auto'
            config.dataset      — dataset name
            config.seed         — random seed
            config.model.{arch, pretrained}
            config.training.{epochs, lr, momentum, weight_decay, lambda_reg,
                              batch_classes, samples_per_class, hard_mining_pool}
            config.fda.{neighborhood_size_multiplier}
            config.proxy.{s, alpha}
            config.evaluation.{eval_interval, cache_dir, compute_l2}
            config.logging.{use_wandb, log_interval}
            config.data.{data_dir, image_size}
    """

    def __init__(self, config: SimpleNamespace):
        self.cfg = config
        self.method = config.method
        if self.method not in VALID_METHODS:
            raise ValueError(
                f"Unknown method {self.method!r}. Choose from {VALID_METHODS}"
            )

        # ── Device ────────────────────────────────────────────────────────
        device_str = getattr(config, "device", "auto")
        if device_str == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device_str)

        # ── Seed ──────────────────────────────────────────────────────────
        seed = getattr(config, "seed", 42)
        torch.manual_seed(seed)

        # ── Hyperparameters (shortcuts) ───────────────────────────────────
        tcfg = config.training
        self.epochs = tcfg.epochs
        self.lr = tcfg.lr
        self.lambda_reg = tcfg.lambda_reg
        self.m = tcfg.batch_classes            # classes per batch
        self.n = tcfg.samples_per_class        # samples per class
        self.B = self.m * self.n               # batch size
        self.K = config.fda.neighborhood_size_multiplier * self.n

        # ── Dataset ───────────────────────────────────────────────────────
        model_name = config.model.name
        data_dir = config.data.data_dir
        train_transform = get_transforms("train", model_name,
                                         config.data.image_size)
        test_transform = get_transforms("test", model_name,
                                        config.data.image_size)
        self.train_dataset = get_dataset(
            config.dataset, split="train", root=data_dir,
            transform=train_transform, model_name=model_name,
        )
        self.test_dataset = get_dataset(
            config.dataset, split="test", root=data_dir,
            transform=test_transform, model_name=model_name,
        )
        self.num_classes = self.train_dataset.num_classes
        self.feature_dim = CLIP_FEATURE_DIMS.get(config.model.arch, 512)

        # ── Models ────────────────────────────────────────────────────────
        self.model_ft = CLIPVisionWrapper.from_pretrained(
            config.model.arch, self.num_classes,
            pretrained=config.model.pretrained,
        ).to(self.device)

        # Frozen pre-trained reference (NEVER gets gradients)
        self.model_pt = self.model_ft.get_frozen_copy().to(self.device)

        # ── Classification head ───────────────────────────────────────────
        self._init_head()

        # ── Regularization loss module ────────────────────────────────────
        self.loss_fn: Optional[nn.Module] = None
        self._init_loss()

        # ── Optimizer ─────────────────────────────────────────────────────
        self._init_optimizer()

        # ── LR scheduler ─────────────────────────────────────────────────
        total_steps = self.epochs * self._steps_per_epoch()
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=0.0,
        )

        # ── Hard class miner ─────────────────────────────────────────────
        self.miner: Optional[HardClassMiner] = None
        if self.method in ("fda", "proxy_fda"):
            self.miner = HardClassMiner(
                self.model_pt, self.model_ft, self.train_dataset,
                m=self.m, n=self.n,
                C=tcfg.hard_mining_pool,
                device=self.device,
            )

        # ── Batch sampler + dataloader ────────────────────────────────────
        self.sampler = ClassBalancedBatchSampler(
            self.train_dataset.labels, m=self.m, n=self.n,
            seed=seed,
        )
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_sampler=self.sampler,
            num_workers=0,      # safe default; override on server
            pin_memory=(self.device.type == "cuda"),
        )

        # ── Logging / checkpoints ─────────────────────────────────────────
        self.log_dir = os.path.join(
            "results", f"{config.dataset}_{self.method}",
        )
        self.tracker = MetricsTracker(
            experiment_name=f"{config.dataset}_{self.method}",
            log_dir=self.log_dir,
            use_wandb=config.logging.use_wandb,
        )
        self.eval_interval = config.evaluation.eval_interval
        self.cache_dir = config.evaluation.cache_dir
        self.global_step = 0

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_head(self) -> None:
        """Set up the classification head: ZeroShot for naive, LP for others."""
        if self.method == "naive":
            # Zero-shot head from CLIP text encoder
            from models.linear_head import ZeroShotHead
            import open_clip
            clip_model, _, _ = open_clip.create_model_and_transforms(
                self.cfg.model.arch,
                pretrained=self.cfg.model.pretrained,
            )
            tokenizer = open_clip.get_tokenizer(self.cfg.model.arch)
            head = ZeroShotHead(
                self.train_dataset.class_names,
                clip_model, tokenizer,
                device=self.device,
            )
            self.model_ft.set_head(head.to(self.device))
        else:
            # LP-FT protocol: train a linear probe on frozen features
            print("Training linear probe for head initialization ...")
            lp_loader = DataLoader(
                self.train_dataset, batch_size=256, shuffle=True,
                num_workers=0, pin_memory=(self.device.type == "cuda"),
            )
            head = train_linear_probe(
                self.model_pt, lp_loader,
                self.feature_dim, self.num_classes,
                epochs=100, lr=0.1, device=self.device,
            )
            self.model_ft.set_head(head.to(self.device))

    def _init_loss(self) -> None:
        """Create the regularization loss module based on self.method."""
        if self.method == "proxy_fda":
            self.loss_fn = ProxyFDALoss(
                feature_dim=self.feature_dim,
                K=self.K,
                batch_size=self.B,
                s=self.cfg.proxy.s,
                alpha=self.cfg.proxy.alpha,
                fda_only=False,
            ).to(self.device)
        elif self.method == "fda":
            self.loss_fn = ProxyFDALoss(
                feature_dim=self.feature_dim,
                K=self.K,
                batch_size=self.B,
                fda_only=True,
            ).to(self.device)
        elif self.method == "l2sp":
            self.loss_fn = L2SP()
        elif self.method == "ldifs":
            self.loss_fn = LDIFS()
        # naive / lpft: no regularization → loss_fn stays None

    def _init_optimizer(self) -> None:
        """Build a single SGD optimizer over all trainable parameters."""
        param_groups = []

        # 1. Fine-tuned model parameters (encoder + head)
        model_params = list(self.model_ft.trainable_parameters())
        param_groups.append({"params": model_params})

        # 2. Loss module parameters (tau, b, proxy generator)
        if self.loss_fn is not None and isinstance(self.loss_fn, nn.Module):
            loss_params = [p for p in self.loss_fn.parameters()
                          if p.requires_grad]
            if loss_params:
                param_groups.append({"params": loss_params})

        self.optimizer = torch.optim.SGD(
            param_groups,
            lr=self.lr,
            momentum=self.cfg.training.momentum,
            weight_decay=self.cfg.training.weight_decay,
        )

    def _steps_per_epoch(self) -> int:
        """Estimate number of optimiser steps per epoch."""
        return len(self.sampler)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one full training epoch.

        Args:
            epoch: 0-indexed epoch number.

        Returns:
            Dict of average metrics over the epoch.
        """
        # ── Hard class mining (once per epoch) ────────────────────────────
        if self.miner is not None:
            hard_classes = self.miner.mine()
            self.sampler.update_class_indices(hard_classes)

        self.model_ft.train()
        self.model_pt.eval()

        epoch_metrics: Dict[str, List[float]] = {
            "task_loss": [], "reg_loss": [], "total_loss": [],
        }

        for batch in self.dataloader:
            images, labels = batch[0], batch[1]
            images = images.to(self.device)
            labels = labels.to(self.device)

            # ── Forward through BOTH models ───────────────────────────────
            with torch.no_grad():
                features_pt = self.model_pt(images, return_features=True)[0]

            features_ft, logits_ft = self.model_ft(
                images, return_features=True,
            )

            # ── Task loss ─────────────────────────────────────────────────
            task_loss = F.cross_entropy(logits_ft, labels)

            # ── Regularization loss ───────────────────────────────────────
            reg_loss: torch.Tensor
            reg_metrics: Dict[str, float] = {}

            if self.method in ("proxy_fda", "fda"):
                reg_loss, reg_metrics = self.loss_fn(features_pt, features_ft)
            elif self.method == "ldifs":
                reg_loss = self.loss_fn(
                    features_ft=features_ft, features_pt=features_pt,
                )
            elif self.method == "l2sp":
                reg_loss = self.loss_fn(self.model_ft, self.model_pt)
            else:
                reg_loss = torch.tensor(0.0, device=self.device)

            # ── Combined loss ─────────────────────────────────────────────
            total_loss = task_loss + self.lambda_reg * reg_loss

            # ── Backward + step ───────────────────────────────────────────
            self.optimizer.zero_grad()
            total_loss.backward()
            # Clip gradients on ALL param groups in the optimizer
            all_params = []
            for pg in self.optimizer.param_groups:
                all_params.extend(pg["params"])
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()

            # ── Logging ───────────────────────────────────────────────────
            step_metrics = {
                "task_loss": task_loss.item(),
                "reg_loss": reg_loss.item() if torch.is_tensor(reg_loss) else reg_loss,
                "total_loss": total_loss.item(),
                "lr": self.optimizer.param_groups[0]["lr"],
            }
            step_metrics.update(reg_metrics)

            # Add tau/b if applicable
            if isinstance(self.loss_fn, ProxyFDALoss):
                step_metrics["tau"] = self.loss_fn.fda_loss.tau.item()
                step_metrics["b"] = self.loss_fn.fda_loss.b.item()

            self.global_step += 1
            if self.global_step % self.cfg.logging.log_interval == 0:
                self.tracker.log_metrics(self.global_step, step_metrics)

            for k in epoch_metrics:
                epoch_metrics[k].append(step_metrics.get(k, 0.0))

        # Average over epoch
        return {k: sum(v) / max(len(v), 1) for k, v in epoch_metrics.items()}

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        eval_dataset_names: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """Evaluate fine-tuning accuracy and concept forgetting.

        Computes:
          - ``ft_acc``: top-1 accuracy on the fine-tuning dataset test set
            (using the trained head directly).
          - ``delta_lp_*``: ΔLP on each evaluation dataset (if provided).
          - ``l2_dist``: mean L2 feature distance (if config enables it).

        Pre-trained ALP values are cached to avoid recomputation.

        Args:
            eval_dataset_names: list of dataset name strings.  Each must be
                loadable via get_dataset(name, ...).

        Returns:
            Dict of all computed metrics.
        """
        self.model_ft.eval()
        results: Dict[str, float] = {}

        # ── Fine-tuning accuracy (direct head evaluation) ─────────────────
        correct = total = 0
        test_loader = DataLoader(
            self.test_dataset, batch_size=256, shuffle=False,
            num_workers=0, pin_memory=(self.device.type == "cuda"),
        )
        with torch.no_grad():
            for batch in test_loader:
                images, labels = batch[0].to(self.device), batch[1]
                _, logits = self.model_ft(images, return_features=True)
                preds = logits.argmax(dim=1).cpu()
                correct += (preds == labels).sum().item()
                total += labels.shape[0]
        results["ft_acc"] = correct / total

        # ── L2 feature distance ──────────────────────────────────────────
        if getattr(self.cfg.evaluation, "compute_l2", True):
            feats_pt_list, feats_ft_list = [], []
            with torch.no_grad():
                for batch in test_loader:
                    imgs = batch[0].to(self.device)
                    f_pt = self.model_pt(imgs, return_features=True)[0]
                    f_ft = self.model_ft(imgs, return_features=True)[0]
                    feats_pt_list.append(f_pt.cpu())
                    feats_ft_list.append(f_ft.cpu())
            results["l2_dist"] = compute_l2_feature_distance(
                torch.cat(feats_pt_list), torch.cat(feats_ft_list),
            )

        # ── ΔLP on evaluation datasets ───────────────────────────────────
        if eval_dataset_names:
            model_name = self.cfg.model.name
            data_dir = self.cfg.data.data_dir
            test_transform = get_transforms(
                "test", model_name, self.cfg.data.image_size,
            )
            for ds_name in eval_dataset_names:
                try:
                    train_ds = get_dataset(
                        ds_name, split="train", root=data_dir,
                        transform=test_transform, model_name=model_name,
                    )
                    test_ds = get_dataset(
                        ds_name, split="test", root=data_dir,
                        transform=test_transform, model_name=model_name,
                    )
                except (FileNotFoundError, RuntimeError) as e:
                    print(f"  Skipping {ds_name}: {e}")
                    continue

                dlp = compute_delta_lp(
                    self.model_ft, self.model_pt,
                    train_ds, test_ds,
                    self.feature_dim, train_ds.num_classes,
                    self.device,
                    cache_dir=self.cache_dir,
                    model_name=self.cfg.model.arch,
                    dataset_name=ds_name,
                )
                results[f"delta_lp_{ds_name}"] = dlp

        self.tracker.log_eval(self.global_step, results)
        return results

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def train(
        self,
        eval_dataset_names: Optional[List[str]] = None,
        resume_from: Optional[str] = None,
    ) -> None:
        """Full training loop.

        Args:
            eval_dataset_names: datasets to compute ΔLP on during evaluation.
            resume_from:        path to checkpoint .pt file to resume from.
        """
        start_epoch = 0

        # ── Resume from checkpoint ────────────────────────────────────────
        if resume_from is not None:
            loss_mod = self.loss_fn if isinstance(self.loss_fn, nn.Module) else None
            start_epoch, _ = load_checkpoint(
                resume_from, self.model_ft,
                optimizer=self.optimizer,
                proxy_fda_loss=loss_mod,
                map_location=self.device,
            )
            start_epoch += 1  # continue from the next epoch
            print(f"Resumed from {resume_from}, starting at epoch {start_epoch}")

        best_acc = 0.0
        ckpt_dir = os.path.join(self.log_dir, "checkpoints")

        for epoch in range(start_epoch, self.epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.epochs}")
            print(f"{'='*60}")

            epoch_metrics = self.train_epoch(epoch)
            print(f"  avg task_loss={epoch_metrics['task_loss']:.4f}  "
                  f"reg_loss={epoch_metrics['reg_loss']:.4f}  "
                  f"total_loss={epoch_metrics['total_loss']:.4f}")

            # ── Evaluation ────────────────────────────────────────────────
            if (epoch + 1) % self.eval_interval == 0 or epoch == self.epochs - 1:
                print("  Evaluating ...")
                eval_results = self.evaluate(eval_dataset_names)
                ft_acc = eval_results["ft_acc"]
                print(f"  ft_acc={ft_acc:.4f}")

                # Save checkpoint
                metrics_snapshot = {
                    "epoch": epoch, **epoch_metrics, **eval_results,
                }
                loss_mod = (
                    self.loss_fn
                    if isinstance(self.loss_fn, nn.Module) else None
                )
                save_checkpoint(
                    self.model_ft, self.optimizer,
                    epoch=epoch, metrics=metrics_snapshot,
                    filepath=os.path.join(ckpt_dir, f"epoch_{epoch}.pt"),
                    proxy_fda_loss=loss_mod,
                )

                # Best model
                if ft_acc > best_acc:
                    best_acc = ft_acc
                    save_checkpoint(
                        self.model_ft, self.optimizer,
                        epoch=epoch, metrics=metrics_snapshot,
                        filepath=os.path.join(ckpt_dir, "best.pt"),
                        proxy_fda_loss=loss_mod,
                    )
                    print(f"  New best ft_acc={best_acc:.4f}  ★")

        # ── Wrap up ───────────────────────────────────────────────────────
        self.tracker.close()
        print(f"\nTraining complete. Best ft_acc={best_acc:.4f}")
        print(f"Results in {self.log_dir}")
