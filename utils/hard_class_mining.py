"""Hard class mining for constructing informative mini-batches (Appendix A).

Greedily selects m classes from a candidate pool of C >> m classes such that
the selected classes are semantically similar and overlap in feature space,
making the kNN search within the batch meaningful.

Algorithm:
  1. Randomly sample C=128 candidate classes; for each, sample n=4 examples
  2. Extract features from both pre-trained (frozen) and fine-tuned models
  3. Pick a random seed class
  4. Greedily add the class with the LARGEST FDA loss (Eq. 2, K=n) relative
     to already-selected classes
  5. Repeat until m=16 classes are selected
  6. Return batch of m*n = 64 samples

greedy_class_selection(class_features, n_select) → List[int]
  Pure tensor logic — testable locally with mock features.

HardClassMiner(model_pt, model_ft, dataset, m, n, C) — server-only
  Runs full algorithm with real model forward passes.

Hard class mining runs once per epoch (not per step — too expensive).
"""

import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Subset

from losses.fda_loss import FDALoss


# ---------------------------------------------------------------------------
# Pure tensor logic (laptop-safe)
# ---------------------------------------------------------------------------

def _fda_loss_between_classes(
    feats_pt_a: Tensor,   # [n, d] pretrained features of class A
    feats_ft_a: Tensor,   # [n, d] finetuned features of class A
    feats_pt_b: Tensor,   # [n, d] pretrained features of class B
    feats_ft_b: Tensor,   # [n, d] finetuned features of class B
    fda: FDALoss,
) -> float:
    """Compute FDA loss (K=n) between the combined features of two classes.

    The two classes are concatenated into a single 2n-sample batch, the kNN
    graph (K=n) is built from pre-trained features, then the FDA loss is
    evaluated on fine-tuned features.  This is the scalar that drives the
    greedy class selection.
    """
    n = feats_pt_a.shape[0]
    K = n  # K = samples per class

    # Combined batch: [2n, d]
    x_pt = torch.cat([feats_pt_a, feats_pt_b], dim=0)
    x_ft = torch.cat([feats_ft_a, feats_ft_b], dim=0)

    # Build kNN graph from pre-trained features (vectorised, no loops)
    f = F.normalize(x_pt, dim=1)                     # [2n, d]
    S = f @ f.T                                       # [2n, 2n]
    B = 2 * n
    S_masked = S.clone()
    S_masked.fill_diagonal_(float("-inf"))

    sim_pos, neighbor_indices = torch.topk(S_masked, K, dim=1)  # [2n, K]

    is_neighbor = torch.zeros(B, B, dtype=torch.bool, device=x_pt.device)
    is_neighbor.scatter_(1, neighbor_indices, True)
    is_self = torch.eye(B, dtype=torch.bool, device=x_pt.device)
    is_negative = ~is_neighbor & ~is_self             # [2n, 2n]

    neg_count = B - K - 1
    neg_col_indices = is_negative.nonzero(as_tuple=False)[:, 1].view(B, neg_count)
    sim_neg = S.gather(1, neg_col_indices)            # [2n, K-1]

    with torch.no_grad():
        loss = fda(x_ft, neighbor_indices, sim_pos, sim_neg)

    return loss.item()


def greedy_class_selection(
    class_features: Dict[int, Tuple[Tensor, Tensor]],
    n_select: int,
    seed_class: Optional[int] = None,
) -> List[int]:
    """Greedy class selection by FDA-loss maximisation.

    This function contains all the selection logic; it is fully testable
    locally with mock features and does not touch any model or dataset.

    Args:
        class_features: mapping from class_id → (feats_pt [n,d], feats_ft [n,d]).
        n_select:        how many classes to select (m).
        seed_class:      optional fixed seed class; random if None.

    Returns:
        List of n_select class ids in selection order.
    """
    all_ids = list(class_features.keys())
    if len(all_ids) < n_select:
        raise ValueError(
            f"Need at least n_select={n_select} candidate classes, "
            f"got {len(all_ids)}."
        )

    # Shared FDALoss module (tau/b initialised; not optimised here)
    device = next(iter(class_features.values()))[0].device
    fda = FDALoss().to(device)
    # Freeze tau/b for selection — we are evaluating structure, not learning
    for p in fda.parameters():
        p.requires_grad_(False)

    # 1. Pick seed class
    if seed_class is None:
        seed_class = random.choice(all_ids)
    selected = [seed_class]
    remaining = [c for c in all_ids if c != seed_class]

    # 2. Greedy loop
    while len(selected) < n_select and remaining:
        best_class = None
        best_score = float("-inf")

        for cand in remaining:
            # Sum FDA loss between candidate and every already-selected class
            score = 0.0
            pt_cand, ft_cand = class_features[cand]
            for sel in selected:
                pt_sel, ft_sel = class_features[sel]
                score += _fda_loss_between_classes(
                    pt_sel, ft_sel, pt_cand, ft_cand, fda
                )
            if score > best_score:
                best_score = score
                best_class = cand

        selected.append(best_class)
        remaining.remove(best_class)

    return selected


# ---------------------------------------------------------------------------
# HardClassMiner — server-only (requires real models + dataset)
# ---------------------------------------------------------------------------

class HardClassMiner:
    """Greedy hard-class-mining sampler (Appendix A).

    Runs once per epoch.  All model forward passes use ``torch.no_grad()``.
    Both the pre-trained and fine-tuned models must accept a batch of images
    and return [B, d] feature tensors via ``model(x, return_features=True)``.

    Args:
        model_pretrained: frozen reference model (must stay in eval mode).
        model_finetuned:  current fine-tuned model.
        dataset:          training dataset with a ``.labels`` attribute
                          (list/array of integer class labels, one per sample).
        m:                classes to select per batch (default 16).
        n:                samples per class (default 4).
        C:                candidate pool size (default 128).
        device:           torch device string or object.
    """

    def __init__(
        self,
        model_pretrained: nn.Module,
        model_finetuned: nn.Module,
        dataset,
        m: int = 16,
        n: int = 4,
        C: int = 128,
        device=None,
    ):
        self.model_pt = model_pretrained
        self.model_ft = model_finetuned
        self.dataset = dataset
        self.m = m
        self.n = n
        self.C = C
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Build class → sample index mapping once
        labels = dataset.labels  # list or 1-D tensor/array of ints
        self._class_to_indices: Dict[int, List[int]] = {}
        for idx, lbl in enumerate(labels):
            lbl = int(lbl)
            self._class_to_indices.setdefault(lbl, []).append(idx)

        self._all_classes = list(self._class_to_indices.keys())

    # ------------------------------------------------------------------

    def mine(self) -> List[int]:
        """Return list of m selected class indices.

        The returned class ids can be passed to
        ``ClassBalancedBatchSampler.update_class_indices()`` to restrict the
        next epoch's batches to these classes.
        """
        # 1. Sample C candidate classes (random, without replacement if possible)
        C_actual = min(self.C, len(self._all_classes))
        candidate_classes = random.sample(self._all_classes, C_actual)

        # 2. For each candidate, sample n examples and extract features
        class_features = self._extract_features(candidate_classes)

        # 3. Run greedy selection
        selected = greedy_class_selection(class_features, self.m)
        return selected

    # ------------------------------------------------------------------

    def _extract_features(
        self, candidate_classes: List[int]
    ) -> Dict[int, Tuple[Tensor, Tensor]]:
        """Extract (pretrained, finetuned) features for each candidate class."""
        result: Dict[int, Tuple[Tensor, Tensor]] = {}

        self.model_pt.eval()
        self.model_ft.eval()

        with torch.no_grad():
            for cls in candidate_classes:
                indices = self._class_to_indices[cls]
                # Sample n indices (with replacement if fewer than n available)
                if len(indices) >= self.n:
                    chosen = random.sample(indices, self.n)
                else:
                    chosen = random.choices(indices, k=self.n)

                imgs = torch.stack(
                    [self.dataset[i][0] for i in chosen]
                ).to(self.device)  # [n, C, H, W]

                feats_pt = self.model_pt(imgs, return_features=True)
                if isinstance(feats_pt, tuple):
                    feats_pt = feats_pt[0]

                feats_ft = self.model_ft(imgs, return_features=True)
                if isinstance(feats_ft, tuple):
                    feats_ft = feats_ft[0]

                result[cls] = (feats_pt.cpu(), feats_ft.cpu())

        return result


# ---------------------------------------------------------------------------
# RandomClassMiner — simple fallback (no model needed)
# ---------------------------------------------------------------------------

class RandomClassMiner:
    """Simple random class sampler — fallback when hard mining is too expensive.

    Randomly selects m classes from the dataset each time ``mine()`` is called.
    Useful for ablations, debugging, or when GPU memory is tight.

    Args:
        dataset: training dataset with a ``.labels`` attribute.
        m:       number of classes to select (default 16).
    """

    def __init__(self, dataset, m: int = 16):
        self.m = m
        labels = dataset.labels
        seen: Dict[int, bool] = {}
        for lbl in labels:
            seen[int(lbl)] = True
        self._all_classes = list(seen.keys())

    def mine(self) -> List[int]:
        """Return m randomly selected class indices."""
        k = min(self.m, len(self._all_classes))
        return random.sample(self._all_classes, k)
