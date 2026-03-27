"""L2 feature-space distance between pre-trained and fine-tuned representations.

Computes the average L2 distance between paired feature vectors:

  L2 = (1/N) Σ_i ||f_θ(x_i) - f_θ̂(x_i)||_2

where θ is the fine-tuned model and θ̂ is the frozen pre-trained model,
both processing the same input images.

Used in Figure 3 alongside OTDD to compare how well each metric correlates
with concept forgetting (ΔLP) during EuroSAT fine-tuning.

compute_l2_feature_distance(features_pretrained, features_finetuned) → float
  Both inputs: [N, d] tensors of L2-normalized feature vectors.
"""

import torch
from torch import Tensor


def compute_l2_feature_distance(
    features_pretrained: Tensor,
    features_finetuned: Tensor,
) -> float:
    """Compute mean per-sample L2 distance between paired feature vectors.

    Args:
        features_pretrained: [N, d] features from the frozen pre-trained model.
        features_finetuned:  [N, d] features from the fine-tuned model.
            Both tensors must have the same shape.

    Returns:
        Mean L2 distance as a Python float.
    """
    if features_pretrained.shape != features_finetuned.shape:
        raise ValueError(
            f"Shape mismatch: pretrained {features_pretrained.shape} vs "
            f"finetuned {features_finetuned.shape}"
        )
    # torch.linalg.norm with dim=1 gives the L2 norm of each row
    diffs = features_finetuned - features_pretrained
    per_sample = torch.linalg.norm(diffs, dim=1)   # [N]
    return per_sample.mean().item()
