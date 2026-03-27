"""Proxy generator network — Figure 6 / Appendix B from the paper.

A lightweight network (~23.6k parameters) that synthesises positive and
negative proxy features from a sample's kNN neighbourhood.  Trained ONLINE
jointly with the main model.

Architecture overview
─────────────────────
1. **Masked self-attention** (non-parametric — 0 learned params)
   Concatenate X_pos and X_neg, apply scaled dot-product attention with a
   block-diagonal mask that prevents cross-set attention.

2. **Positive pooling branch h^+**  (two Conv1d layers)
   Conv1d(d, h, 1) → ReLU → Conv1d(h, n_p⁺, 1) → transpose → softmax
   Produces pooling weights S_pos [batch, K, n_p⁺], then:
     P_pos      = Ẋ_pos · S_pos          ∈ [batch, d, n_p⁺]   (convex combo)
     sim_est⁺   = S_posᵀ · ŵ_pos         ∈ [batch, n_p⁺]

3. **Negative pooling branch h⁻**  (same structure, different output size)
   Produces P_neg [batch, d, n_p⁻] and sim_est⁻ [batch, n_p⁻].

n_p⁺ = max(1, ⌊s·K⌋),  n_p⁻ = max(1, ⌊s·(B-K-1)⌋),  default s = 0.4.
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ProxyGenerator(nn.Module):
    """Generates positive and negative proxy features via attention + pooling.

    Args:
        feature_dim: d — dimensionality of feature vectors (e.g. 512).
        K:           neighbourhood size (positive set size per sample).
        batch_size:  B — total number of samples in a batch.
        s:           proxy ratio (default 0.4).
        hidden_dim:  hidden channel count for the conv layers.  When ``None``
                     it is chosen automatically to keep total params near 23.6k.
    """

    def __init__(
        self,
        feature_dim: int,
        K: int,
        batch_size: int,
        s: float = 0.4,
        hidden_dim: int | None = None,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.K = K
        self.B = batch_size
        self.s = s

        self.n_p_pos = max(1, int(s * K))
        self.n_p_neg = max(1, int(s * (batch_size - K - 1)))

        # Auto-select hidden dim so total params land near ~23.6k
        if hidden_dim is None:
            # 2·d·h + 2·h + h·(n_p_pos + n_p_neg) + (n_p_pos + n_p_neg) ≈ 23.6k
            target = 23_600
            denom = 2 * feature_dim + 2 + self.n_p_pos + self.n_p_neg
            hidden_dim = max(1, round((target - self.n_p_pos - self.n_p_neg) / denom))
        self.hidden_dim = hidden_dim

        # -- Positive pooling branch h⁺ -----------------------------------
        self.conv_pos_1 = nn.Conv1d(feature_dim, hidden_dim, kernel_size=1)
        self.conv_pos_2 = nn.Conv1d(hidden_dim, self.n_p_pos, kernel_size=1)

        # -- Negative pooling branch h⁻ -----------------------------------
        self.conv_neg_1 = nn.Conv1d(feature_dim, hidden_dim, kernel_size=1)
        self.conv_neg_2 = nn.Conv1d(hidden_dim, self.n_p_neg, kernel_size=1)

        self._inv_sqrt_d = 1.0 / math.sqrt(feature_dim)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        X_pos: Tensor,    # [batch, d, K]
        X_neg: Tensor,    # [batch, d, N_neg]  where N_neg = B-K-1
        sim_pos: Tensor,  # [batch, K]
        sim_neg: Tensor,  # [batch, N_neg]
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Returns:
            P_pos:       [batch, d, n_p_pos]  — positive proxy features
            P_neg:       [batch, d, n_p_neg]  — negative proxy features
            sim_est_pos: [batch, n_p_pos]     — pooled similarity estimates
            sim_est_neg: [batch, n_p_neg]     — pooled similarity estimates
        """
        K = X_pos.shape[2]
        N_neg = X_neg.shape[2]

        # ── 1. Masked self-attention (non-parametric) ────────────────────
        X_dot_pos, X_dot_neg = self._masked_attention(X_pos, X_neg, K, N_neg)

        # ── 2. Positive pooling branch ───────────────────────────────────
        P_pos, sim_est_pos = self._pool(
            X_dot_pos, sim_pos, self.conv_pos_1, self.conv_pos_2,
        )

        # ── 3. Negative pooling branch ───────────────────────────────────
        P_neg, sim_est_neg = self._pool(
            X_dot_neg, sim_neg, self.conv_neg_1, self.conv_neg_2,
        )

        return P_pos, P_neg, sim_est_pos, sim_est_neg

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _masked_attention(
        self,
        X_pos: Tensor,  # [batch, d, K]
        X_neg: Tensor,  # [batch, d, N_neg]
        K: int,
        N_neg: int,
    ) -> Tuple[Tensor, Tensor]:
        """Scaled dot-product self-attention with block-diagonal mask.

        Positive tokens only attend to positives; negative tokens only attend
        to negatives.  No learned parameters — just raw Q=K=V attention.
        """
        # Concatenate along token dim: [batch, d, K+N_neg]
        X_cat = torch.cat([X_pos, X_neg], dim=2)
        # Transpose to [batch, L, d]  (L = K + N_neg = B-1)
        X = X_cat.transpose(1, 2)
        L = X.shape[1]

        # Attention scores: [batch, L, L]
        scores = torch.bmm(X, X.transpose(1, 2)) * self._inv_sqrt_d

        # Block-diagonal mask: allow within-set, block cross-set
        # Build once, cache on the correct device
        mask = self._get_attention_mask(K, N_neg, X.device)  # [L, L] bool
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        # Guard against all-inf rows (single-token sets) → NaN
        attn_weights = attn_weights.nan_to_num(0.0)

        out = torch.bmm(attn_weights, X)  # [batch, L, d]
        out = out.transpose(1, 2)         # [batch, d, L]

        X_dot_pos = out[:, :, :K]          # [batch, d, K]
        X_dot_neg = out[:, :, K:]          # [batch, d, N_neg]
        return X_dot_pos, X_dot_neg

    @staticmethod
    def _get_attention_mask(K: int, N_neg: int, device: torch.device) -> Tensor:
        """Return a bool mask [L, L] where True = BLOCKED.

        Structure:  ┌────────┬──────────┐
                    │ False  │  True    │  ← pos × pos | pos × neg
                    ├────────┼──────────┤
                    │ True   │  False   │  ← neg × pos | neg × neg
                    └────────┴──────────┘
        """
        L = K + N_neg
        mask = torch.ones(L, L, dtype=torch.bool, device=device)
        mask[:K, :K] = False       # pos ↔ pos: allowed
        mask[K:, K:] = False       # neg ↔ neg: allowed
        return mask

    @staticmethod
    def _pool(
        X_dot: Tensor,     # [batch, d, T]  (T = K or N_neg)
        sim: Tensor,       # [batch, T]
        conv1: nn.Conv1d,
        conv2: nn.Conv1d,
    ) -> Tuple[Tensor, Tensor]:
        """Learned pooling: two conv layers → softmax → convex combination.

        Returns:
            P:       [batch, d, n_p]  — proxy features
            sim_est: [batch, n_p]     — pooled pre-trained similarity estimates
        """
        # Conv layers: [batch, d, T] → [batch, n_p, T]
        h = F.relu(conv1(X_dot))
        S = conv2(h)                           # [batch, n_p, T]

        # Transpose so softmax runs over T (token / sample dim)
        S = S.transpose(1, 2)                  # [batch, T, n_p]
        S = F.softmax(S, dim=1)                # normalised over T → convex weights

        # Proxy features: convex combination of attended features
        # X_dot [batch, d, T] @ S [batch, T, n_p] → [batch, d, n_p]
        P = torch.bmm(X_dot, S)

        # Pooled similarity estimates: weighted sum of pre-trained sims
        # S^T [batch, n_p, T] @ sim [batch, T, 1] → [batch, n_p, 1]
        sim_est = torch.bmm(S.transpose(1, 2), sim.unsqueeze(-1)).squeeze(-1)

        return P, sim_est
