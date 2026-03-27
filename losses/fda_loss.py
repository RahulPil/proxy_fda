"""Feature Distribution Alignment (FDA) loss — Equation 2 from the paper.

L_FDA^i = (1/(|X|-1)) * Σ_{j≠i} log(1 + exp(w_ij * (-cos(x_i, x_j)/τ + b)))

Sign convention (CRITICAL — getting this wrong inverts the loss):
  w_ij = +ŵ_ij  for j ∈ R_i  (neighbour)       →  pull together
  w_ij = -ŵ_ij  for j ∉ R_i  (non-neighbour)    →  push apart

  ŵ_ij are PRE-TRAINED cosine similarities (transferred from the kNN graph).
  cos(x_i, x_j) is computed on FINE-TUNED features.

τ (temperature) and b (bias) are LEARNABLE nn.Parameters, initialised from
SigLIP (Zhai et al., 2023): τ = log(10) ≈ 2.3026, b = -10.

At initialisation the loss is dominated by non-neighbour terms because b is
large and negative.  As τ and b are learned jointly with the model, the
balance between pulling neighbours and pushing non-neighbours self-adjusts.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FDALoss(nn.Module):
    """Feature Distribution Alignment loss (Equation 2).

    Registered parameters (learned jointly with the model):
        tau  — temperature, init log(10) ≈ 2.3026
        b    — bias, init -10.0

    Forward signature:
        features_ft      [B, d]       fine-tuned features (carries grad)
        neighbor_indices  [B, K]       kNN indices from pre-trained features
        sim_pos           [B, K]       pre-trained cosine sims to neighbours
        sim_neg           [B, B-K-1]   pre-trained cosine sims to non-neighbours
        → scalar loss (batch mean)
    """

    def __init__(
        self,
        tau_init: float = math.log(10),   # ≈ 2.302585
        b_init: float = -10.0,
    ):
        super().__init__()
        self.tau = nn.Parameter(torch.tensor(tau_init, dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor(b_init, dtype=torch.float32))

    def forward(
        self,
        features_ft: Tensor,          # [B, d]
        neighbor_indices: Tensor,      # [B, K]
        sim_pos: Tensor,               # [B, K]
        sim_neg: Tensor,               # [B, B-K-1]
    ) -> Tensor:
        B = features_ft.shape[0]
        K = neighbor_indices.shape[1]
        device = features_ft.device

        # ------------------------------------------------------------------
        # 1.  Cosine similarity matrix of FINE-TUNED features [B, B]
        # ------------------------------------------------------------------
        feat_norm = F.normalize(features_ft, dim=1)
        cos_ft = feat_norm @ feat_norm.T                         # [B, B]

        # ------------------------------------------------------------------
        # 2.  Weight matrix W [B, B]
        #
        #     W[i, j] = +ŵ_ij   if j is a neighbour of i   (pull together)
        #     W[i, j] = -ŵ_ij   if j is a non-neighbour     (push apart)
        #     W[i, i] = 0       (diagonal — masked out later)
        # ------------------------------------------------------------------
        W = torch.zeros(B, B, device=device)

        # Scatter positive pre-trained similarities into neighbour positions
        W.scatter_(1, neighbor_indices, sim_pos)

        # Compute non-neighbour column indices for each row
        is_neighbor = torch.zeros(B, B, dtype=torch.bool, device=device)
        is_neighbor.scatter_(1, neighbor_indices, True)
        is_self = torch.eye(B, dtype=torch.bool, device=device)
        is_neg = ~is_neighbor & ~is_self                          # [B, B]

        neg_col_idx = is_neg.nonzero(as_tuple=False)[:, 1].view(B, B - K - 1)

        # Scatter NEGATED pre-trained similarities into non-neighbour positions
        W.scatter_(1, neg_col_idx, -sim_neg)

        # ------------------------------------------------------------------
        # 3.  Per-pair sigmoid loss (softplus for numerical stability)
        #
        #     logit_ij = W[i,j] * (-cos_ft[i,j] / τ  +  b)
        #     loss_ij  = log(1 + exp(logit_ij))  =  softplus(logit_ij)
        #
        #     Neighbour  (W > 0, cos_ft high):  logit is negative → loss ≈ 0  ✓
        #     Non-nbr    (W < 0, cos_ft low):   logit is negative → loss ≈ 0  ✓
        #     Violations of structure push logits positive → higher loss.
        # ------------------------------------------------------------------
        logits = W * (-cos_ft / self.tau + self.b)                # [B, B]
        loss_matrix = F.softplus(logits)                          # [B, B]

        # ------------------------------------------------------------------
        # 4.  Mask diagonal (self-pairs), average over pairs then batch
        #
        #     per-sample: (1/(B-1)) * Σ_{j≠i} loss_ij
        #     batch:      (1/B) * Σ_i  per-sample_i
        # ------------------------------------------------------------------
        off_diag = loss_matrix[~is_self].view(B, B - 1)           # [B, B-1]
        per_sample = off_diag.mean(dim=1)                         # [B]
        return per_sample.mean()                                  # scalar
