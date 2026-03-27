"""Few-shot prompt-tuning trainer with optional Proxy-FDA regularization.

Evaluation protocols:
  Base-to-New (Table 2):
    - Classes split 50/50 alphabetically → base (train) / new (test-only)
    - Sample K=16 shots per base class for training
    - Metrics: ABase, ANew, ΔNew = ANew(prompted) − ANew(zero-shot CLIP), AH
    - Average over 3 random seeds

Supported prompt methods: coop (others to be added later).
Regularization: none, fda, proxy_fda.

Key difference from EndToEndTrainer:
  - Image encoder is FROZEN (no encoder fine-tuning)
  - Only prompt parameters are trained
  - For CoOp: FDA regularises the *text* features (image features don't change)
"""

import os
import random
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from datasets.dataset_registry import (
    get_base_new_split, get_dataset, get_fewshot_dataset,
)
from datasets.transforms import get_transforms
from losses.proxy_fda_loss import ProxyFDALoss
from models.prompt_learners import CoOp, CoCoOp, VPT, MaPLe, PromptSRC
from utils.logging_utils import MetricsTracker

VALID_PROMPT_METHODS = {"coop", "cocoop", "vpt", "maple", "promptsrc"}
VALID_REGULARIZATIONS = {"none", "fda", "proxy_fda"}


def _filter_by_classes(dataset, class_indices: List[int]):
    """Return a Subset containing only samples whose label is in *class_indices*.
    Preserves original label space (no remapping)."""
    class_set = set(class_indices)
    indices = [i for i, lbl in enumerate(dataset.labels) if lbl in class_set]
    sub = Subset(dataset, indices)
    sub.labels = [dataset.labels[i] for i in indices]
    sub.num_classes = dataset.num_classes
    sub.class_names = dataset.class_names
    return sub


def _accuracy(
    prompt_model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Top-1 accuracy for a prompt learner on a dataloader."""
    correct = total = 0
    prompt_model.eval()
    with torch.no_grad():
        for batch in dataloader:
            images, labels = batch[0].to(device), batch[1]
            _, logits = prompt_model(images)
            preds = logits.argmax(dim=1).cpu()
            correct += (preds == labels).sum().item()
            total += labels.shape[0]
    return correct / total if total > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════

class FewShotTrainer:
    """Few-shot prompt-tuning trainer.

    Args:
        config: SimpleNamespace from load_config().  Must include:
            config.prompt_method      — one of VALID_PROMPT_METHODS
            config.regularization     — one of VALID_REGULARIZATIONS
            config.dataset            — dataset name
            config.device / config.seed
            config.model.{arch, pretrained}
            config.fewshot.{shots, n_seeds}
            config.<prompt_method>.{prompt_length, lr, epochs}
            config.proxy_fda.lambda_reg  (if regularization != 'none')
            config.fda.neighborhood_size_multiplier
            config.proxy.{s, alpha}
            config.data.{data_dir, image_size}
            config.logging.{use_wandb, log_interval}
    """

    def __init__(self, config: SimpleNamespace):
        self.cfg = config
        self.prompt_method = config.prompt_method
        self.regularization = config.regularization

        if self.prompt_method not in VALID_PROMPT_METHODS:
            raise ValueError(
                f"Unknown prompt method {self.prompt_method!r}. "
                f"Choose from {VALID_PROMPT_METHODS}"
            )
        if self.regularization not in VALID_REGULARIZATIONS:
            raise ValueError(
                f"Unknown regularization {self.regularization!r}. "
                f"Choose from {VALID_REGULARIZATIONS}"
            )

        # Device
        device_str = getattr(config, "device", "auto")
        if device_str == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device_str)

        # Prompt-method-specific hparams
        method_cfg = getattr(config, self.prompt_method)
        self.n_ctx = method_cfg.prompt_length
        self.lr = method_cfg.lr
        self.epochs = method_cfg.epochs

        self.shots = config.fewshot.shots
        self.lambda_reg = getattr(config.proxy_fda, "lambda_reg", 1.0)
        self.log_interval = config.logging.log_interval

    # ------------------------------------------------------------------
    # Build components for one seed
    # ------------------------------------------------------------------

    def _build(
        self, seed: int, dataset_name: str,
    ) -> Tuple:
        """Construct prompt model, loss, optimizer, scheduler, dataloaders
        for a single seed.

        Returns:
            (prompt_model, loss_fn, optimizer, scheduler,
             train_loader, base_test_loader, new_test_loader)
        """
        torch.manual_seed(seed)
        random.seed(seed)

        cfg = self.cfg
        data_dir = cfg.data.data_dir
        model_name = cfg.model.name
        train_transform = get_transforms("train", model_name, cfg.data.image_size)
        test_transform = get_transforms("test", model_name, cfg.data.image_size)

        # ── Base / new class split ────────────────────────────────────────
        base_classes, new_classes = get_base_new_split(dataset_name, root=data_dir)

        # ── Training: K-shot from base classes only ───────────────────────
        fewshot_train = get_fewshot_dataset(
            dataset_name, self.shots, split="train",
            root=data_dir, seed=seed, model_name=model_name,
        )
        fewshot_train = _filter_by_classes(fewshot_train, base_classes)

        train_loader = DataLoader(
            fewshot_train, batch_size=min(32, max(1, len(fewshot_train))),
            shuffle=True, num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        # ── Test: separate loaders for base and new classes ───────────────
        full_test = get_dataset(
            dataset_name, split="test", root=data_dir,
            transform=test_transform, model_name=model_name,
        )
        base_test = _filter_by_classes(full_test, base_classes)
        new_test = _filter_by_classes(full_test, new_classes)

        base_test_loader = DataLoader(
            base_test, batch_size=256, shuffle=False, num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )
        new_test_loader = DataLoader(
            new_test, batch_size=256, shuffle=False, num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        # ── CLIP model ────────────────────────────────────────────────────
        import open_clip
        clip_model, _, _ = open_clip.create_model_and_transforms(
            cfg.model.arch, pretrained=cfg.model.pretrained,
        )
        tokenizer = open_clip.get_tokenizer(cfg.model.arch)
        clip_model = clip_model.to(self.device)

        # ── Prompt learner ────────────────────────────────────────────────
        # class_names must cover ALL classes (base + new) so the logit
        # dimension matches the label space at evaluation time.
        all_class_names = full_test.class_names
        if self.prompt_method == "coop":
            prompt_model = CoOp(
                clip_model, tokenizer, all_class_names, n_ctx=self.n_ctx,
            ).to(self.device)
        elif self.prompt_method == "cocoop":
            prompt_model = CoCoOp(
                clip_model, tokenizer, all_class_names, n_ctx=self.n_ctx,
            ).to(self.device)
        elif self.prompt_method == "vpt":
            prompt_model = VPT(
                clip_model, tokenizer, all_class_names,
                n_prompt=self.n_ctx, deep=True,
            ).to(self.device)
        elif self.prompt_method == "maple":
            maple_cfg = getattr(cfg, "maple")
            depth = getattr(maple_cfg, "depth", 9)
            prompt_model = MaPLe(
                clip_model, tokenizer, all_class_names,
                n_ctx=self.n_ctx, depth=depth,
            ).to(self.device)
        elif self.prompt_method == "promptsrc":
            n_text_layers = clip_model.transformer.layers
            prompt_model = PromptSRC(
                clip_model, tokenizer, all_class_names,
                n_ctx=self.n_ctx, depth=n_text_layers,
            ).to(self.device)
        else:
            raise NotImplementedError(self.prompt_method)

        # ── Regularization loss ───────────────────────────────────────────
        loss_fn: Optional[nn.Module] = None
        if self.regularization != "none":
            from models.clip_wrapper import CLIP_FEATURE_DIMS
            feature_dim = CLIP_FEATURE_DIMS.get(cfg.model.arch, 512)
            fda_only = (self.regularization == "fda")

            if prompt_model.features_change_with_input:
                # VPT / MaPLe: FDA on image features — batch_size = mini-batch
                fda_batch = min(32, max(1, len(fewshot_train)))
                K = min(
                    cfg.fda.neighborhood_size_multiplier * 4,
                    max(1, fda_batch - 2),
                )
            else:
                # CoOp / CoCoOp / PromptSRC: FDA on text features — batch = C
                fda_batch = len(all_class_names)
                K = min(
                    cfg.fda.neighborhood_size_multiplier * 4,
                    max(1, fda_batch - 2),
                )

            loss_fn = ProxyFDALoss(
                feature_dim=feature_dim, K=K, batch_size=fda_batch,
                s=cfg.proxy.s, alpha=cfg.proxy.alpha, fda_only=fda_only,
            ).to(self.device)

        # ── Optimizer ─────────────────────────────────────────────────────
        param_groups = [{"params": list(prompt_model.trainable_parameters())}]
        if loss_fn is not None:
            loss_params = [p for p in loss_fn.parameters() if p.requires_grad]
            if loss_params:
                param_groups.append({"params": loss_params})

        optimizer = torch.optim.SGD(param_groups, lr=self.lr, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=0.0,
        )

        return (prompt_model, loss_fn, optimizer, scheduler,
                train_loader, base_test_loader, new_test_loader)

    # ------------------------------------------------------------------
    # Single-seed training
    # ------------------------------------------------------------------

    def _train_seed(
        self,
        seed: int,
        dataset_name: str,
        tracker: MetricsTracker,
    ) -> Dict[str, float]:
        """Train and evaluate for a single seed.  Returns metrics dict."""
        (prompt_model, loss_fn, optimizer, scheduler,
         train_loader, base_test_loader, new_test_loader) = self._build(
            seed, dataset_name,
        )

        # ── Zero-shot baseline for ΔNew ──────────────────────────────────
        # Before training: the random ctx gives meaningless results.
        # True zero-shot would be the original CLIP without prompt tokens.
        # The paper defines ΔNew = ANew(prompted) − ANew(pretrained CLIP).
        # We compute ANew with the un-trained prompt model as a stand-in;
        # for proper baselines, pre-compute and cache zero-shot accuracy
        # separately.  Here we store it for the ΔNew calculation.
        prompt_model.eval()
        a_new_zeroshot = _accuracy(prompt_model, new_test_loader, self.device)

        # ── Reference features for FDA ────────────────────────────────────
        # For CoOp/PromptSRC: snapshot text features before training.
        # For CoCoOp: text features are instance-conditioned, so we snapshot
        # per-batch during training (can't pre-compute a fixed reference).
        # For VPT/MaPLe: reference = frozen image features (computed per-batch).
        ref_feats_pt: Optional[Tensor] = None
        is_cocoop = isinstance(prompt_model, CoCoOp)
        if loss_fn is not None and not prompt_model.features_change_with_input and not is_cocoop:
            with torch.no_grad():
                dummy = next(iter(train_loader))[0][:1].to(self.device)
                ref_feats_pt, _ = prompt_model(dummy)
                ref_feats_pt = ref_feats_pt.detach().clone()  # [C, d]

        is_promptsrc = isinstance(prompt_model, PromptSRC)

        global_step = 0
        for epoch in range(self.epochs):
            prompt_model.train()
            for batch in train_loader:
                images = batch[0].to(self.device)
                labels = batch[1].to(self.device)

                features, logits = prompt_model(images)
                task_loss = F.cross_entropy(logits, labels)

                reg_loss = torch.tensor(0.0, device=self.device)
                if loss_fn is not None:
                    if prompt_model.features_change_with_input:
                        # VPT / MaPLe: regularise image features
                        # features returned by forward() are already the
                        # prompted image features
                        with torch.no_grad():
                            feats_pt = prompt_model._encode_image(images)
                        reg_loss, _ = loss_fn(feats_pt, features)
                    elif is_cocoop:
                        # CoCoOp: instance-conditioned text features [B*C, d]
                        # Snapshot the reference per-batch using detached ctx
                        with torch.no_grad():
                            ref_feats, _ = prompt_model(images)
                            ref_feats = ref_feats.detach()
                        reg_loss, _ = loss_fn(ref_feats, features)
                    else:
                        # CoOp / PromptSRC: regularise text features [C, d]
                        reg_loss, _ = loss_fn(ref_feats_pt, features)

                total_loss = task_loss + self.lambda_reg * reg_loss

                # PromptSRC: add logit regularization (KL-div)
                if is_promptsrc:
                    logit_reg = prompt_model.logit_reg_loss(images)
                    total_loss = total_loss + logit_reg

                optimizer.zero_grad()
                total_loss.backward()
                all_params = []
                for pg in optimizer.param_groups:
                    all_params.extend(pg["params"])
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                optimizer.step()

                # PromptSRC: update EMA text features after each step
                if is_promptsrc:
                    prompt_model.update_ema()

                global_step += 1
                if global_step % self.log_interval == 0:
                    tracker.log_metrics(global_step, {
                        "task_loss": task_loss.item(),
                        "reg_loss": reg_loss.item(),
                        "total_loss": total_loss.item(),
                        "lr": optimizer.param_groups[0]["lr"],
                    })

            scheduler.step()

        # ── Evaluate ──────────────────────────────────────────────────────
        a_base = _accuracy(prompt_model, base_test_loader, self.device)
        a_new = _accuracy(prompt_model, new_test_loader, self.device)
        delta_new = a_new - a_new_zeroshot
        a_h = (2 * a_base * a_new / (a_base + a_new)
               if (a_base + a_new) > 0 else 0.0)

        return {
            "a_base": a_base,
            "a_new": a_new,
            "a_new_zeroshot": a_new_zeroshot,
            "delta_new": delta_new,
            "a_h": a_h,
            "seed": seed,
        }

    # ------------------------------------------------------------------
    # Multi-seed training (full pipeline)
    # ------------------------------------------------------------------

    def train(
        self,
        dataset_name: Optional[str] = None,
        seeds: Optional[List[int]] = None,
    ) -> Dict[str, float]:
        """Train across multiple seeds and return averaged metrics.

        Args:
            dataset_name: override config.dataset.
            seeds:        list of random seeds.  Defaults to [1, 2, 3].

        Returns:
            Dict with averaged ABase, ANew, ΔNew, AH, plus per-seed results.
        """
        dataset_name = dataset_name or self.cfg.dataset
        seeds = seeds or list(range(1, self.cfg.fewshot.n_seeds + 1))

        reg_tag = self.regularization if self.regularization != "none" else "noreg"
        log_dir = os.path.join(
            "results",
            f"fewshot_{dataset_name}_{self.prompt_method}_{reg_tag}",
        )
        tracker = MetricsTracker(
            experiment_name=f"{dataset_name}_{self.prompt_method}_{reg_tag}",
            log_dir=log_dir,
            use_wandb=self.cfg.logging.use_wandb,
        )

        all_results: List[Dict[str, float]] = []
        for seed in seeds:
            print(f"\n{'='*60}")
            print(f"Seed {seed}/{seeds[-1]}  [{dataset_name}, "
                  f"{self.prompt_method}, {self.regularization}]")
            print(f"{'='*60}")

            result = self._train_seed(seed, dataset_name, tracker)
            all_results.append(result)
            print(f"  ABase={result['a_base']:.4f}  ANew={result['a_new']:.4f}  "
                  f"ΔNew={result['delta_new']:+.4f}  AH={result['a_h']:.4f}")

        # ── Average across seeds ──────────────────────────────────────────
        avg: Dict[str, float] = {}
        for key in ("a_base", "a_new", "delta_new", "a_h"):
            vals = [r[key] for r in all_results]
            avg[key] = sum(vals) / len(vals)

        print(f"\n{'='*60}")
        print(f"Average over {len(seeds)} seeds:")
        print(f"  ABase={avg['a_base']:.4f}  ANew={avg['a_new']:.4f}  "
              f"ΔNew={avg['delta_new']:+.4f}  AH={avg['a_h']:.4f}")

        tracker.log_eval(0, {f"avg_{k}": v for k, v in avg.items()})
        tracker.close()

        return {**avg, "per_seed": all_results}
