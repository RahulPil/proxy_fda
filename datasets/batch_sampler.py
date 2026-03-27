"""Class-balanced batch sampler for Proxy-FDA training.

Each batch contains exactly m classes with n samples each → B = m * n = 64.

Use as batch_sampler in DataLoader:
    loader = DataLoader(dataset, batch_sampler=ClassBalancedBatchSampler(labels))

Hard class mining plugs in via update_class_indices() at the start of each
epoch to restrict which classes can be drawn (see utils/hard_class_mining.py).
"""

import random
from typing import Iterator, List, Optional

from torch.utils.data import Sampler


class ClassBalancedBatchSampler(Sampler):
    """Yields batches of indices with exactly m classes and n samples per class.

    Args:
        dataset_labels: Sequence of integer class labels, one per dataset sample.
        m:              Number of classes per batch (default 16).
        n:              Number of samples per class per batch (default 4).
        class_indices:  Optional list of class labels to restrict sampling to.
                        When None, all classes present in dataset_labels are used.
                        Pass a subset here for hard-class-mining integration.
        seed:           Optional random seed for reproducibility.

    The number of batches per epoch is defined as
        floor(total_samples_in_available_classes / B)
    so roughly each sample appears once per epoch on average.

    When a class has fewer than n samples (few-shot regime), samples are drawn
    with replacement to pad the class up to exactly n samples.
    """

    def __init__(
        self,
        dataset_labels,
        m: int = 16,
        n: int = 4,
        class_indices: Optional[List[int]] = None,
        seed: Optional[int] = None,
    ):
        self.m = m
        self.n = n
        self._seed = seed
        self._rng = random.Random(seed)

        # Build class → [sample_index, ...] mapping from the full label list
        self._class_to_indices: dict = {}
        for idx, label in enumerate(dataset_labels):
            self._class_to_indices.setdefault(int(label), []).append(idx)

        # Initialise the pool of classes we draw from
        self._set_available_classes(class_indices)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def update_class_indices(self, class_indices: List[int]) -> None:
        """Restrict the sampling pool to the given classes.

        Called at the start of each epoch by HardClassMiner to focus batches
        on semantically difficult class combinations.

        Args:
            class_indices: List of class labels to allow. Must be a subset of
                           the labels seen during construction.
        """
        self._set_available_classes(class_indices)

    def reset_class_indices(self) -> None:
        """Restore the full set of classes (undo any hard-mining restriction)."""
        self._set_available_classes(None)

    # ------------------------------------------------------------------
    # Sampler interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._n_batches

    def __iter__(self) -> Iterator[List[int]]:
        for _ in range(self._n_batches):
            yield self._sample_one_batch()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _set_available_classes(self, class_indices: Optional[List[int]]) -> None:
        if class_indices is None:
            self._available_classes = sorted(self._class_to_indices.keys())
        else:
            self._available_classes = [
                c for c in class_indices if c in self._class_to_indices
            ]

        if len(self._available_classes) < self.m:
            raise ValueError(
                f"ClassBalancedBatchSampler: need at least m={self.m} classes, "
                f"but only {len(self._available_classes)} are available."
            )

        total = sum(len(self._class_to_indices[c]) for c in self._available_classes)
        self._n_batches = max(1, total // (self.m * self.n))

    def _sample_one_batch(self) -> List[int]:
        """Sample m classes, then n indices per class."""
        chosen_classes = self._rng.sample(self._available_classes, self.m)
        indices: List[int] = []
        for cls in chosen_classes:
            pool = self._class_to_indices[cls]
            if len(pool) >= self.n:
                sampled = self._rng.sample(pool, self.n)
            else:
                # Fewer samples than n (few-shot): resample with replacement
                sampled = self._rng.choices(pool, k=self.n)
            indices.extend(sampled)
        return indices
