"""k-Nearest Neighbor graph construction for Proxy-FDA batches.

All operations are fully vectorized — no Python for-loops over batch size B.

Key invariant: the kNN graph is ALWAYS built from PRE-TRAINED features and
then used to partition FINE-TUNED features. Never build the graph from the
model being trained.
"""

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def compute_knn_graph(
    features: Tensor,
    K: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Build a kNN graph from pre-trained features within a batch.

    Args:
        features: [B, d] pre-trained feature batch. Raw or L2-normalised —
                  we always L2-normalise internally before computing cosine
                  similarity.
        K:        Neighbourhood size. Must satisfy 1 ≤ K ≤ B-2 so that there
                  is at least one non-neighbour (excluding self) per sample.
                  Paper default: K = 2*n where n = samples_per_class = 4.

    Returns:
        neighbor_indices: [B, K]       — column indices of K nearest neighbours
                                         per row (self excluded).
        sim_positive:     [B, K]       — cosine similarities to those neighbours.
        sim_negative:     [B, B-K-1]   — cosine similarities to the remaining
                                         B-K-1 non-self, non-neighbour samples,
                                         in their natural column order.

    Shapes sanity check:
        B=64, K=8  →  neighbor_indices (64,8), sim_positive (64,8),
                       sim_negative (64,55)
    """
    B = features.shape[0]
    if K < 1 or K > B - 2:
        raise ValueError(
            f"K must be in [1, B-2] = [1, {B-2}], got K={K}. "
            "Each sample needs at least one non-neighbour (excluding self)."
        )

    # 1. L2-normalise so dot product == cosine similarity
    f = F.normalize(features, dim=1)           # [B, d]

    # 2. Pairwise cosine similarity matrix
    S = f @ f.T                                # [B, B], values in [-1, 1]

    # 3. Mask out self-similarities before top-K (set diagonal to -inf)
    S_masked = S.clone()
    S_masked.fill_diagonal_(float("-inf"))

    # 4. Top-K per row → neighbours
    sim_positive, neighbor_indices = torch.topk(S_masked, K, dim=1)  # [B, K]

    # 5. Build non-neighbour mask: True where j ≠ i AND j ∉ R_i
    is_neighbor = torch.zeros(B, B, dtype=torch.bool, device=features.device)
    is_neighbor.scatter_(1, neighbor_indices, True)       # mark K neighbours

    is_self = torch.eye(B, dtype=torch.bool, device=features.device)

    is_negative = ~is_neighbor & ~is_self                 # [B, B]
    # Each row now has exactly B - K - 1 True entries

    # 6. Extract negative similarities in row-major column order
    #    nonzero() on a 2-D bool tensor returns sorted (row, col) pairs,
    #    so reshaping the column indices gives us [B, B-K-1] correctly.
    neg_count = B - K - 1
    neg_col_indices = is_negative.nonzero(as_tuple=False)[:, 1].view(B, neg_count)
    sim_negative = S.gather(1, neg_col_indices)           # [B, B-K-1]

    return neighbor_indices, sim_positive, sim_negative


def partition_batch(
    features_finetuned: Tensor,
    neighbor_indices: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Partition fine-tuned features into neighbour and non-neighbour sets.

    The partition mirrors the kNN graph computed from PRE-TRAINED features:
    same neighbour indices are used to split FINE-TUNED features, so the FDA
    loss operates on fine-tuned cosine similarities while the graph structure
    comes from the frozen model.

    Args:
        features_finetuned: [B, d] fine-tuned feature batch.
        neighbor_indices:   [B, K] from compute_knn_graph on pre-trained feats.

    Returns:
        X_pos: [B, K, d]       — fine-tuned features of the K neighbours.
        X_neg: [B, B-K-1, d]   — fine-tuned features of the non-neighbours
                                  (self excluded), in natural column order.
    """
    B, d = features_finetuned.shape
    K = neighbor_indices.shape[1]

    # X_pos: advanced indexing on the batch dimension
    # neighbor_indices [B, K] → result [B, K, d]
    X_pos = features_finetuned[neighbor_indices]          # [B, K, d]

    # X_neg: rebuild the negative mask, extract column indices, then index
    is_neighbor = torch.zeros(B, B, dtype=torch.bool, device=features_finetuned.device)
    is_neighbor.scatter_(1, neighbor_indices, True)
    is_self = torch.eye(B, dtype=torch.bool, device=features_finetuned.device)
    is_negative = ~is_neighbor & ~is_self                 # [B, B]

    neg_count = B - K - 1
    neg_col_indices = is_negative.nonzero(as_tuple=False)[:, 1].view(B, neg_count)
    X_neg = features_finetuned[neg_col_indices]           # [B, B-K-1, d]

    return X_pos, X_neg
