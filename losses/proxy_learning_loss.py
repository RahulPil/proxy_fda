"""Proxy learning loss for training the proxy generator — Equations 3–4.

L_proxy = L_{P⁺} + L_{P⁻}

L_{P⁺} = (1/n_p⁺) Σ_j (1/|X|) Σ_{x_l} softplus(w_l · (-cos(p_j⁺, x_l)/τ + b))
         + α · L_var(P⁺)

Sign convention:
  L_{P⁺}:  w_l = +1 if x_l ∈ neighbours,  w_l = -1 if x_l ∈ non-neighbours
  L_{P⁻}:  w_l = -1 if x_l ∈ neighbours,  w_l = +1 if x_l ∈ non-neighbours
  (flipped so positive proxies land in the positive manifold and vice-versa)

L_var(P) = (1/d) Σ_j max(0, 1 − √(Var(P_j,:) + ε))
  Encourages high variance (diversity) across proxies.  α=5, ε=1e-8.

τ and b are SHARED with FDALoss.  Pass them explicitly in forward(), or
let the module fall back to its own defaults (useful for standalone tests).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ProxyLearningLoss(nn.Module):
    """Loss for training the proxy generator online (Equations 3–4).

    Args:
        alpha:    weight for the variance-diversity term (default 5.0, fixed).
        epsilon:  numerical stability inside √Var (default 1e-8).
        tau_init: fallback τ init when not sharing with FDALoss.
        b_init:   fallback b init when not sharing with FDALoss.
    """

    def __init__(
        self,
        alpha: float = 5.0,
        epsilon: float = 1e-8,
        tau_init: float | None = math.log(10),
        b_init: float | None = -10.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.epsilon = epsilon
        # Fallback τ / b — created only when tau_init/b_init are provided.
        # When used inside ProxyFDALoss, pass tau_init=None so these are not
        # registered (avoids duplicate / unused parameters).
        if tau_init is not None and b_init is not None:
            self.tau = nn.Parameter(torch.tensor(tau_init, dtype=torch.float32))
            self.b = nn.Parameter(torch.tensor(b_init, dtype=torch.float32))
        else:
            self.tau = None
            self.b = None

    def forward(
        self,
        P_pos: Tensor,
        P_neg: Tensor,
        X_all: Tensor,
        pos_mask: Tensor,
        tau: Tensor | None = None,
        b: Tensor | None = None,
    ) -> Tensor:
        """Compute the proxy learning loss.

        Supports two calling conventions:

        **Per-sample** (for standalone tests):
            P_pos    [n_p⁺, d]
            P_neg    [n_p⁻, d]
            X_all    [N, d]
            pos_mask [N]      bool — True for neighbour features

        **Batched** (for integration with ProxyFDALoss):
            P_pos    [B, d, n_p⁺]
            P_neg    [B, d, n_p⁻]
            X_all    [B, d]        — full batch features (shared across samples)
            pos_mask [B, N]        bool — per-sample neighbour mask

        Args:
            tau: shared τ from FDALoss.  Falls back to self.tau if None.
            b:   shared b from FDALoss.  Falls back to self.b if None.

        Returns:
            Scalar proxy learning loss.
        """
        tau = tau if tau is not None else self.tau
        b = b if b is not None else self.b

        if P_pos.dim() == 2:
            return self._per_sample(P_pos, P_neg, X_all, pos_mask, tau, b)
        return self._batched(P_pos, P_neg, X_all, pos_mask, tau, b)

    # ------------------------------------------------------------------
    # Per-sample path
    # ------------------------------------------------------------------

    def _per_sample(
        self,
        P_pos: Tensor,     # [n_p⁺, d]
        P_neg: Tensor,     # [n_p⁻, d]
        X_all: Tensor,     # [N, d]
        pos_mask: Tensor,  # [N] bool
        tau: Tensor,
        b: Tensor,
    ) -> Tensor:
        X_norm = F.normalize(X_all, dim=1)                      # [N, d]

        # Weights: +1 for neighbours, -1 for non-neighbours (L_{P⁺})
        w_pos = torch.where(pos_mask, 1.0, -1.0)                # [N]
        w_neg = -w_pos                                           # flipped for L_{P⁻}

        L_Pp = self._sigmoid_term(P_pos, X_norm, w_pos, tau, b)
        L_Pn = self._sigmoid_term(P_neg, X_norm, w_neg, tau, b)

        L_var_p = self._variance_loss(P_pos)
        L_var_n = self._variance_loss(P_neg)

        return (L_Pp + self.alpha * L_var_p) + (L_Pn + self.alpha * L_var_n)

    # ------------------------------------------------------------------
    # Batched path
    # ------------------------------------------------------------------

    def _batched(
        self,
        P_pos: Tensor,     # [B, d, n_p⁺]
        P_neg: Tensor,     # [B, d, n_p⁻]
        X_all: Tensor,     # [B, d]
        pos_mask: Tensor,  # [B, N] bool
        tau: Tensor,
        b: Tensor,
    ) -> Tensor:
        Bs = P_pos.shape[0]
        X_norm = F.normalize(X_all, dim=1)                      # [N, d]
        N = X_norm.shape[0]

        w_pos = torch.where(pos_mask, 1.0, -1.0)                # [B, N]
        w_neg = -w_pos

        # Positive proxies: [B, d, n_p⁺] → [B, n_p⁺, d]
        Pp_norm = F.normalize(P_pos.transpose(1, 2), dim=2)     # [B, n_p⁺, d]
        cos_pp = Pp_norm @ X_norm.T                              # [B, n_p⁺, N]
        logits_pp = w_pos.unsqueeze(1) * (-cos_pp / tau + b)    # [B, n_p⁺, N]
        L_Pp = F.softplus(logits_pp).mean(dim=[1, 2]).mean()    # scalar

        # Negative proxies
        Pn_norm = F.normalize(P_neg.transpose(1, 2), dim=2)
        cos_pn = Pn_norm @ X_norm.T
        logits_pn = w_neg.unsqueeze(1) * (-cos_pn / tau + b)
        L_Pn = F.softplus(logits_pn).mean(dim=[1, 2]).mean()

        # Variance loss per sample, then average
        L_var_p = self._variance_loss_batched(P_pos)
        L_var_n = self._variance_loss_batched(P_neg)

        return (L_Pp + self.alpha * L_var_p) + (L_Pn + self.alpha * L_var_n)

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _sigmoid_term(
        self,
        P: Tensor,       # [n_p, d]
        X_norm: Tensor,  # [N, d] (already L2-normalised)
        w: Tensor,        # [N]
        tau: Tensor,
        b: Tensor,
    ) -> Tensor:
        """Compute (1/n_p)(1/N) ΣΣ softplus(w · (-cos/τ + b))."""
        P_norm = F.normalize(P, dim=1)           # [n_p, d]
        cos = P_norm @ X_norm.T                   # [n_p, N]
        logits = w.unsqueeze(0) * (-cos / tau + b)  # [n_p, N]
        return F.softplus(logits).mean()

    def _variance_loss(self, P: Tensor) -> Tensor:
        """L_var for a single set of proxies [n_p, d]."""
        if P.shape[0] <= 1:
            # Cannot compute meaningful variance with a single proxy
            return torch.zeros(1, device=P.device, dtype=P.dtype).squeeze()
        # Variance across proxies for each feature dimension
        var = P.var(dim=0)                        # [d]
        return torch.clamp(1.0 - torch.sqrt(var + self.epsilon), min=0.0).mean()

    def _variance_loss_batched(self, P: Tensor) -> Tensor:
        """L_var for batched proxies [B, d, n_p]."""
        if P.shape[2] <= 1:
            return torch.zeros(1, device=P.device, dtype=P.dtype).squeeze()
        # Variance along the proxy dimension (dim=2) for each feature dim
        var = P.var(dim=2)                        # [B, d]
        per_sample = torch.clamp(1.0 - torch.sqrt(var + self.epsilon), min=0.0).mean(dim=1)
        return per_sample.mean()
