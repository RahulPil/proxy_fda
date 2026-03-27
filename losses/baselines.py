"""Baseline regularization methods for fine-tuning (Phase 5).

All training losses share a common interface:
    loss_module(model_finetuned, model_pretrained,
                features_ft=None, features_pt=None) → scalar Tensor

This lets the trainer call any method uniformly, passing whichever arguments
each method actually needs (L2SP ignores features; LDIFS ignores models).

Methods
-------
L2SP      Weight-space L2 regularization (Li et al., 2018).
LDIFS     Point-wise feature-space regularization (Mukhoti et al., 2024).
wise_ft   Post-hoc weight-space ensemble (Wortsman et al., 2022b) — not a
          training loss; call AFTER training to merge weights.
"""

import copy
from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# L2SP
# ---------------------------------------------------------------------------

class L2SP(nn.Module):
    """L2-SP: weight-space regularization towards pre-trained weights.

    L_L2SP = λ · Σ_{θ} ‖θ − θ̂‖²

    where θ are the fine-tuned parameters and θ̂ are the frozen pre-trained
    parameters.  The sum runs over all *paired* parameters (zip of the two
    models' parameter lists) — so the two models must share the same
    architecture.

    The scale factor λ is applied *outside* this module by the trainer so
    that it can be swept independently.  forward() returns the raw sum.

    Args:
        None — stateless; stores no parameters.

    Reference:
        Li et al. "Explicit Inductive Bias for Transfer Learning with
        Convolutional Networks." ICML 2018.
    """

    def forward(
        self,
        model_finetuned: nn.Module,
        model_pretrained: nn.Module,
        features_ft: Optional[Tensor] = None,
        features_pt: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute L2-SP loss.

        Args:
            model_finetuned:  model being trained (parameters carry grad).
            model_pretrained: frozen reference model (detached inside).
            features_ft:      ignored (present for interface compatibility).
            features_pt:      ignored.

        Returns:
            Scalar: Σ_θ ‖θ − θ̂‖²  (non-negative, differentiable w.r.t. θ).
        """
        loss = torch.tensor(0.0, device=next(model_finetuned.parameters()).device)
        for p_ft, p_pt in zip(
            model_finetuned.parameters(), model_pretrained.parameters()
        ):
            loss = loss + (p_ft - p_pt.detach()).pow(2).sum()
        return loss


# ---------------------------------------------------------------------------
# LDIFS
# ---------------------------------------------------------------------------

class LDIFS(nn.Module):
    """LDIFS: point-wise feature-space regularization.

    L_LDIFS = (1/B) · Σ_i ‖f_θ(xᵢ) − f_θ̂(xᵢ)‖²

    The pre-trained features are detached; gradients flow only through the
    fine-tuned features.

    Args:
        None — stateless.

    Reference:
        Mukhoti et al. "Fine-tuning can cripple your foundation model;
        preserving features may be the solution." ICLR 2024.
    """

    def forward(
        self,
        model_finetuned: Optional[nn.Module] = None,
        model_pretrained: Optional[nn.Module] = None,
        features_ft: Optional[Tensor] = None,
        features_pt: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute LDIFS loss.

        Args:
            model_finetuned:  ignored (features must be pre-computed by caller).
            model_pretrained: ignored.
            features_ft: [B, d] fine-tuned features (carries grad).
            features_pt: [B, d] pre-trained features (detached inside).

        Returns:
            Scalar: (1/B) Σ_i ‖features_ft[i] − features_pt[i]‖²
        """
        if features_ft is None or features_pt is None:
            raise ValueError(
                "LDIFS requires features_ft and features_pt. "
                "Pre-compute them before calling this loss."
            )
        return (features_ft - features_pt.detach()).pow(2).mean()


# ---------------------------------------------------------------------------
# WiSE-FT
# ---------------------------------------------------------------------------

def wise_ft(
    model_pretrained: nn.Module,
    model_finetuned: nn.Module,
    alpha: float,
) -> nn.Module:
    """WiSE-FT: weight-space ensembling of pre-trained and fine-tuned models.

    θ_merged = α · θ_pretrained  +  (1 − α) · θ_finetuned

    This is a **post-hoc** operation — call it after training is complete.
    It is NOT a training loss.  alpha is typically tuned on a validation set
    in the range [0, 1]:
        alpha = 0 → purely fine-tuned model
        alpha = 1 → purely pre-trained model

    The merged model is a deep copy; neither input model is modified.

    Args:
        model_pretrained: frozen reference model.
        model_finetuned:  trained model.
        alpha:            interpolation weight for the pre-trained end [0, 1].

    Returns:
        New model (same class/architecture) with interpolated parameters.
        All parameters are detached (no gradient history).

    Reference:
        Wortsman et al. "Model soups: averaging weights of multiple fine-tuned
        models improves accuracy without increasing inference time." ICML 2022.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    merged = copy.deepcopy(model_finetuned)

    with torch.no_grad():
        for p_merged, p_pt, p_ft in zip(
            merged.parameters(),
            model_pretrained.parameters(),
            model_finetuned.parameters(),
        ):
            p_merged.copy_(alpha * p_pt + (1.0 - alpha) * p_ft)

    return merged
