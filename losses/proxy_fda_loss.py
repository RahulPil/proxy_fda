"""Full Proxy-FDA loss — Equation 5 from the paper.

L = (1/B) Σ_i ( L_task^i  +  λ · L_Proxy-FDA^i )

This module computes L_Proxy-FDA (the regularisation term only).  The task
loss (cross-entropy) is added by the trainer.

L_Proxy-FDA^i = L_FDA( {[X_i⁺, P_i⁺], [X_i⁻, P_i⁻]},
                        {[ŵ_i⁺, ŵ_i^{p+}], [ŵ_i⁻, ŵ_i^{p-}]} )

Pipeline per forward call:
  1. kNN graph from pre-trained features  → neighbour indices + sims
  2. Partition fine-tuned features        → X_pos, X_neg
  3. Proxy generator                      → P_pos, P_neg, sim_est±
  4. Augmented FDA loss (real + proxy)
  5. Proxy learning loss (trains generator online)
  6. total = fda_loss + proxy_learning_loss

In **fda_only** mode steps 3, 5 are skipped (ablation / baseline).
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from losses.fda_loss import FDALoss
from losses.proxy_generator import ProxyGenerator
from losses.proxy_learning_loss import ProxyLearningLoss
from utils.knn import compute_knn_graph, partition_batch


class ProxyFDALoss(nn.Module):
    """Complete Proxy-FDA regularisation loss.

    Submodules owned (registered as children so .parameters() picks them up):
      - ``fda_loss``:             FDALoss   — owns learnable τ and b
      - ``proxy_generator``:      ProxyGenerator   (absent in fda_only mode)
      - ``proxy_learning_loss``:  ProxyLearningLoss (absent in fda_only mode)

    Args:
        feature_dim:  d — feature dimensionality.
        K:            kNN neighbourhood size.
        batch_size:   B — expected batch size.
        s:            proxy ratio (default 0.4).
        alpha:        variance-loss weight in proxy learning (default 5.0).
        fda_only:     skip proxy generation (pure FDA baseline).
    """

    def __init__(
        self,
        feature_dim: int = 512,
        K: int = 8,
        batch_size: int = 64,
        s: float = 0.4,
        alpha: float = 5.0,
        fda_only: bool = False,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.K = K
        self.batch_size = batch_size
        self.fda_only = fda_only

        # FDA loss (always present — owns τ and b)
        self.fda_loss = FDALoss()

        # Proxy components (absent in fda_only mode)
        if not fda_only:
            self.proxy_generator = ProxyGenerator(feature_dim, K, batch_size, s)
            self.proxy_learning_loss = ProxyLearningLoss(
                alpha=alpha, tau_init=None, b_init=None,
            )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x_pretrained: Tensor,   # [B, d] — frozen model features (no grad)
        x_finetuned: Tensor,    # [B, d] — trainable model features
    ) -> Tuple[Tensor, Dict[str, float]]:
        """Compute the Proxy-FDA (or FDA-only) regularisation loss.

        Returns:
            total_loss: scalar tensor (differentiable).
            metrics:    dict with ``fda_loss``, ``proxy_loss``, ``total_loss``
                        (float values, for logging only).
        """
        B = x_finetuned.shape[0]

        # ── 1. kNN graph from pre-trained features ───────────────────────
        neighbor_idx, sim_pos, sim_neg = compute_knn_graph(x_pretrained, self.K)

        # ── FDA-only path ────────────────────────────────────────────────
        if self.fda_only:
            fda_val = self.fda_loss(x_finetuned, neighbor_idx, sim_pos, sim_neg)
            metrics = {
                "fda_loss": fda_val.item(),
                "proxy_loss": 0.0,
                "total_loss": fda_val.item(),
            }
            return fda_val, metrics

        # ── 2. Partition fine-tuned features ──────────────────────────────
        X_pos_ft, X_neg_ft = partition_batch(x_finetuned, neighbor_idx)
        # X_pos_ft [B, K, d],  X_neg_ft [B, B-K-1, d]

        # ── 3. Generate proxies ──────────────────────────────────────────
        P_pos, P_neg, sim_est_pos, sim_est_neg = self.proxy_generator(
            X_pos_ft.transpose(1, 2),   # [B, d, K]
            X_neg_ft.transpose(1, 2),   # [B, d, B-K-1]
            sim_pos,
            sim_neg,
        )
        # P_pos [B, d, n_p⁺],  P_neg [B, d, n_p⁻]
        # sim_est_pos [B, n_p⁺],  sim_est_neg [B, n_p⁻]

        # ── 4. Augmented FDA loss ────────────────────────────────────────
        fda_val = self._augmented_fda(
            x_finetuned,
            X_pos_ft, X_neg_ft,
            P_pos, P_neg,
            sim_pos, sim_neg,
            sim_est_pos, sim_est_neg,
        )

        # ── 5. Proxy learning loss ───────────────────────────────────────
        # Build per-sample neighbour mask [B, B]
        pos_mask = torch.zeros(B, B, dtype=torch.bool, device=x_finetuned.device)
        pos_mask.scatter_(1, neighbor_idx, True)

        proxy_val = self.proxy_learning_loss(
            P_pos, P_neg, x_finetuned, pos_mask,
            tau=self.fda_loss.tau,
            b=self.fda_loss.b,
        )

        # ── 6. Total ─────────────────────────────────────────────────────
        total = fda_val + proxy_val
        metrics = {
            "fda_loss": fda_val.item(),
            "proxy_loss": proxy_val.item(),
            "total_loss": total.item(),
        }
        return total, metrics

    # ------------------------------------------------------------------
    # Augmented FDA (vectorised over the batch)
    # ------------------------------------------------------------------

    def _augmented_fda(
        self,
        x_ft: Tensor,           # [B, d]
        X_pos_ft: Tensor,       # [B, K, d]
        X_neg_ft: Tensor,       # [B, B-K-1, d]
        P_pos: Tensor,          # [B, d, n_p⁺]
        P_neg: Tensor,          # [B, d, n_p⁻]
        sim_pos: Tensor,        # [B, K]
        sim_neg: Tensor,        # [B, B-K-1]
        sim_est_pos: Tensor,    # [B, n_p⁺]
        sim_est_neg: Tensor,    # [B, n_p⁻]
    ) -> Tensor:
        """Compute FDA loss on the augmented (real + proxy) neighbourhood.

        For each sample *i* the loss is:

          (1/M) Σ_j softplus( w_j · (−cos(x_i, x_j^aug) / τ + b) )

        where M = K + n_p⁺ + (B−K−1) + n_p⁻  (all non-self features).
        """
        tau = self.fda_loss.tau
        b = self.fda_loss.b

        # ── Augmented positive set: [B, K + n_p⁺, d] ────────────────────
        P_pos_t = P_pos.transpose(1, 2)                           # [B, n_p⁺, d]
        aug_pos = torch.cat([X_pos_ft, P_pos_t], dim=1)           # [B, K+n_p⁺, d]
        aug_w_pos = torch.cat([sim_pos, sim_est_pos], dim=1)      # [B, K+n_p⁺]

        # ── Augmented negative set: [B, (B-K-1) + n_p⁻, d] ─────────────
        P_neg_t = P_neg.transpose(1, 2)
        aug_neg = torch.cat([X_neg_ft, P_neg_t], dim=1)
        aug_w_neg = torch.cat([sim_neg, sim_est_neg], dim=1)

        # ── Cosine sims: x_ft[i] vs augmented features ──────────────────
        x_norm = F.normalize(x_ft, dim=1)                         # [B, d]
        pos_norm = F.normalize(aug_pos, dim=2)                     # [B, K+n_p⁺, d]
        neg_norm = F.normalize(aug_neg, dim=2)

        # bmm: [B, *, d] @ [B, d, 1] → [B, *, 1] → squeeze
        cos_pos = torch.bmm(pos_norm, x_norm.unsqueeze(2)).squeeze(2)  # [B, K+n_p⁺]
        cos_neg = torch.bmm(neg_norm, x_norm.unsqueeze(2)).squeeze(2)  # [B, N_neg_aug]

        # ── Per-pair logits (same sign convention as FDALoss) ────────────
        # Positive neighbours: w = +ŵ  → pull together
        logits_pos = aug_w_pos * (-cos_pos / tau + b)
        # Negative non-neighbours: w = −ŵ  → push apart
        logits_neg = (-aug_w_neg) * (-cos_neg / tau + b)

        # ── Average per sample, then batch mean ─────────────────────────
        M = aug_pos.shape[1] + aug_neg.shape[1]
        per_sample = (
            F.softplus(logits_pos).sum(dim=1)
            + F.softplus(logits_neg).sum(dim=1)
        ) / M
        return per_sample.mean()
