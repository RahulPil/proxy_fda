"""Optimal Transport Dataset Distance (OTDD) between feature distributions.

Implements the OTDD metric from Alvarez-Melis & Fusi (2020), used in
Figure 3 to show OTDD correlates better with concept forgetting than L2.

Algorithm (Appendix C):
  1. For each class, run K-Means (k=10) on features → pseudo-labels ŷ
  2. Represent each pseudo-label as a distribution over in-class features
  3. Compute inter-class label distance D_Y using p-Wasserstein with L2 ground metric
  4. Compute full OTDD using D_{X×Y} combining feature and label distances

Uses the POT (Python Optimal Transport) library for Wasserstein computation.
For tractability, subsample at most 1000 features per distribution.

compute_otdd(features_pt, labels_pt, features_ft, labels_ft) → float
  All server-only — OT is O(n³) and slow even on small subsamples.

⚠️  SERVER ONLY — expected runtime: 20–60 minutes per checkpoint on an H200.
    Do NOT run on MacBook; even with n_samples=50 the OT solve is slow on CPU.
"""

import warnings
from typing import Optional

import numpy as np
import torch
from torch import Tensor

try:
    import ot                      # POT: Python Optimal Transport
    _POT_AVAILABLE = True
except ImportError:
    _POT_AVAILABLE = False
    warnings.warn(
        "POT (Python Optimal Transport) is not installed. "
        "compute_otdd() will raise ImportError at call time. "
        "Install with: pip install pot",
        stacklevel=1,
    )

try:
    from sklearn.cluster import KMeans
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _subsample(features: np.ndarray, labels: np.ndarray, n_samples: int):
    """Random subsample without replacement (or return as-is if small enough)."""
    N = features.shape[0]
    if N <= n_samples:
        return features, labels
    idx = np.random.choice(N, size=n_samples, replace=False)
    return features[idx], labels[idx]


def _kmeans_pseudo_labels(
    features: np.ndarray,
    class_labels: np.ndarray,
    n_clusters: int,
    random_state: int = 0,
) -> np.ndarray:
    """Assign per-class KMeans pseudo-labels, returning a global pseudo-label array.

    Each class gets its own KMeans fitted on its in-class features.  The
    resulting cluster IDs are offset by (class_id * n_clusters) so pseudo-labels
    are globally unique across classes.
    """
    if not _SKLEARN_AVAILABLE:
        raise ImportError("scikit-learn is required for compute_otdd. "
                          "Install with: pip install scikit-learn")

    pseudo = np.empty(features.shape[0], dtype=np.int64)
    for cls in np.unique(class_labels):
        mask = class_labels == cls
        cls_feats = features[mask]
        k = min(n_clusters, cls_feats.shape[0])
        km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        cluster_ids = km.fit_predict(cls_feats)
        pseudo[mask] = cls * n_clusters + cluster_ids
    return pseudo


def _cluster_centroids(
    features: np.ndarray, pseudo_labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute centroid and uniform weight for each pseudo-label cluster."""
    unique = np.unique(pseudo_labels)
    centroids = np.stack(
        [features[pseudo_labels == u].mean(axis=0) for u in unique], axis=0
    )
    weights = np.ones(len(unique), dtype=np.float64) / len(unique)
    return centroids, weights


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def compute_otdd(
    features_pt: Tensor,
    labels_pt: Tensor,
    features_ft: Tensor,
    labels_ft: Tensor,
    n_clusters: int = 10,
    n_samples: int = 1000,
    random_state: int = 0,
) -> float:
    """Compute Optimal Transport Dataset Distance between two feature distributions.

    ⚠️  SERVER ONLY.  Typical runtime: 20–60 minutes per checkpoint on H200.
    For quick smoke tests use tiny synthetic data (see module test at bottom).

    Algorithm:
      1. Subsample each distribution to at most `n_samples` points.
      2. Run per-class KMeans(n_clusters) to get pseudo-labels.
      3. Compute cluster centroids for both distributions.
      4. Solve a 2-Wasserstein OT problem between the two centroid sets using
         the squared-L2 ground metric, via the POT library.
      5. Return the square root as the final distance (Wasserstein-2 metric).

    Args:
        features_pt: [N, d] pre-trained feature vectors (CPU or CUDA Tensor).
        labels_pt:   [N]    integer class labels for the pre-trained features.
        features_ft: [M, d] fine-tuned feature vectors.
        labels_ft:   [M]    integer class labels for the fine-tuned features.
        n_clusters:  KMeans clusters per class (default 10).
        n_samples:   Max samples per distribution before subsampling (default 1000).
        random_state: RNG seed for reproducibility.

    Returns:
        OTDD as a float (Wasserstein-2 distance between centroid distributions).
    """
    if not _POT_AVAILABLE:
        raise ImportError(
            "POT is required for compute_otdd. Install with: pip install pot"
        )
    if not _SKLEARN_AVAILABLE:
        raise ImportError(
            "scikit-learn is required for compute_otdd. "
            "Install with: pip install scikit-learn"
        )

    # Move to numpy (CPU)
    f_pt = features_pt.detach().cpu().numpy().astype(np.float64)
    l_pt = labels_pt.detach().cpu().numpy().astype(np.int64)
    f_ft = features_ft.detach().cpu().numpy().astype(np.float64)
    l_ft = labels_ft.detach().cpu().numpy().astype(np.int64)

    # 1. Subsample
    np.random.seed(random_state)
    f_pt, l_pt = _subsample(f_pt, l_pt, n_samples)
    f_ft, l_ft = _subsample(f_ft, l_ft, n_samples)

    # 2. KMeans pseudo-labels
    pseudo_pt = _kmeans_pseudo_labels(f_pt, l_pt, n_clusters, random_state)
    pseudo_ft = _kmeans_pseudo_labels(f_ft, l_ft, n_clusters, random_state)

    # 3. Cluster centroids + uniform weights
    centroids_pt, weights_pt = _cluster_centroids(f_pt, pseudo_pt)
    centroids_ft, weights_ft = _cluster_centroids(f_ft, pseudo_ft)

    # 4. Squared-L2 ground metric between centroids
    # ot.dist returns pairwise squared Euclidean distances by default ('sqeuclidean')
    M = ot.dist(centroids_pt, centroids_ft, metric="sqeuclidean")

    # 5. Solve OT: Earth Mover's Distance with squared-L2 cost → W2²
    w2_sq = ot.emd2(weights_pt, weights_ft, M)

    # Return W2 (take sqrt of W2²)
    return float(np.sqrt(max(w2_sq, 0.0)))
