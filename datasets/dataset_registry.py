"""Dataset registry for all datasets used in Proxy-FDA experiments.

Public API:
  get_dataset(name, split, root, download, transform, shots) -> WrappedDataset
  get_fewshot_dataset(name, shots_per_class, split, root, seed) -> WrappedDataset
  get_base_new_split(name, root) -> (base_class_indices, new_class_indices)

Supported names:
  Auto-download: cifar10, cifar100, mnist, svhn, dtd, eurosat, gtsrb,
                 stanford_cars, caltech101, oxford_pets, flowers102,
                 food101, fgvc_aircraft, sun397
  Manual:        imagenet, resisc45, ucf101
"""

import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms as T


# ---------------------------------------------------------------------------
# Hard-coded class name lists for datasets that lack a .classes attribute
# ---------------------------------------------------------------------------

_GTSRB_CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing (>3.5t)", "Right-of-way at intersection",
    "Priority road", "Yield", "Stop", "No vehicles", "No vehicles (>3.5t)",
    "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road",
    "Road narrows right", "Road work", "Traffic signals", "Pedestrians",
    "Children crossing", "Bicycles crossing", "Beware ice/snow",
    "Wild animals crossing", "End restrictions", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End no passing", "End no passing (>3.5t)",
]  # 43 classes

_EUROSAT_CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake",
]  # 10 classes

_FLOWERS102_CLASS_NAMES = [f"flower_{i:03d}" for i in range(102)]  # placeholder
_MNIST_CLASS_NAMES = [str(i) for i in range(10)]
_SVHN_CLASS_NAMES = [str(i) for i in range(10)]


# ---------------------------------------------------------------------------
# WrappedDataset — adds .num_classes / .class_names, applies transform
# ---------------------------------------------------------------------------

class WrappedDataset(Dataset):
    """Thin wrapper that standardises the interface of any torchvision dataset.

    Attributes:
        num_classes (int): Total number of classes.
        class_names (List[str]): Ordered list of class name strings.
        labels (List[int]): Per-sample integer labels (same length as dataset).
    """

    def __init__(
        self,
        base_dataset: Dataset,
        class_names: List[str],
        labels: List[int],
        transform=None,
    ):
        self.base_dataset = base_dataset
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.labels = labels  # List[int], len == len(self)
        self._transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        img, label = self.base_dataset[idx]
        # base_dataset always returns PIL images (we pass transform=None to tv)
        if self._transform is not None:
            img = self._transform(img)
        else:
            img = T.ToTensor()(img)
        return img, int(label)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_labels(base_dataset) -> List[int]:
    """Extract integer labels without loading images where possible."""
    for attr in ("targets", "labels", "_labels"):
        if hasattr(base_dataset, attr):
            vals = getattr(base_dataset, attr)
            if vals is not None:
                return [int(v) for v in vals]
    if hasattr(base_dataset, "samples"):    # ImageFolder-style
        return [s[1] for s in base_dataset.samples]
    if hasattr(base_dataset, "_samples"):   # GTSRB
        return [s[1] for s in base_dataset._samples]
    if hasattr(base_dataset, "_image_files") and hasattr(base_dataset, "_labels"):
        return [int(l) for l in base_dataset._labels]
    # Last resort — will call __getitem__ (slow, may trigger image loads)
    print(f"Warning: extracting labels by iterating {len(base_dataset)} samples (slow)…")
    return [int(base_dataset[i][1]) for i in range(len(base_dataset))]


def _stratified_split(
    labels: List[int], train_frac: float = 0.8, seed: int = 0
) -> Tuple[List[int], List[int]]:
    """Return (train_indices, test_indices) via stratified shuffle split."""
    rng = random.Random(seed)
    class_to_indices: dict = {}
    for idx, lbl in enumerate(labels):
        class_to_indices.setdefault(lbl, []).append(idx)
    train_idx, test_idx = [], []
    for idxs in class_to_indices.values():
        shuffled = idxs[:]
        rng.shuffle(shuffled)
        cut = max(1, int(len(shuffled) * train_frac))
        train_idx.extend(shuffled[:cut])
        test_idx.extend(shuffled[cut:])
    return train_idx, test_idx


def _subsample_shots(
    wrapped: WrappedDataset, shots_per_class: int, seed: int = 0
) -> "WrappedDataset":
    """Return a new WrappedDataset with ≤ shots_per_class samples per class."""
    rng = random.Random(seed)
    class_to_indices: dict = {}
    for idx, lbl in enumerate(wrapped.labels):
        class_to_indices.setdefault(lbl, []).append(idx)
    selected: List[int] = []
    for lbl in sorted(class_to_indices):
        idxs = class_to_indices[lbl][:]
        rng.shuffle(idxs)
        selected.extend(idxs[:shots_per_class])
    subset = Subset(wrapped.base_dataset, selected)
    subset_labels = [wrapped.labels[i] for i in selected]
    return WrappedDataset(subset, wrapped.class_names, subset_labels, wrapped._transform)


# ---------------------------------------------------------------------------
# Custom dataset classes for datasets not in torchvision
# ---------------------------------------------------------------------------

class _FolderDataset(Dataset):
    """ImageFolder-style dataset reading class-named subdirectories.

    Expected layout:
        root/
          class_a/image1.jpg
          class_b/image2.png
          …
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, root: str):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.root}\n"
                "Please download the dataset and place it at the path above."
            )
        class_dirs = sorted(
            p for p in self.root.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        if not class_dirs:
            raise FileNotFoundError(f"No class subdirectories found in {self.root}")
        self.classes = [d.name for d in class_dirs]
        self._class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples: List[Tuple[Path, int]] = []
        for d in class_dirs:
            label = self._class_to_idx[d.name]
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in self.EXTENSIONS:
                    self.samples.append((f, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return img, label


# ---------------------------------------------------------------------------
# Per-dataset factory functions  (all return (base_dataset, class_names))
# ---------------------------------------------------------------------------

def _make_cifar10(split: str, root: str, download: bool):
    train = split == "train"
    ds = datasets.CIFAR10(root, train=train, transform=None, download=download)
    return ds, list(ds.classes)


def _make_cifar100(split: str, root: str, download: bool):
    train = split == "train"
    ds = datasets.CIFAR100(root, train=train, transform=None, download=download)
    return ds, list(ds.classes)


def _make_mnist(split: str, root: str, download: bool):
    train = split == "train"
    ds = datasets.MNIST(root, train=train, transform=None, download=download)
    return ds, _MNIST_CLASS_NAMES


def _make_svhn(split: str, root: str, download: bool):
    tv_split = "train" if split == "train" else "test"
    ds = datasets.SVHN(root, split=tv_split, transform=None, download=download)
    return ds, _SVHN_CLASS_NAMES


def _make_dtd(split: str, root: str, download: bool):
    tv_split = split if split in ("train", "val", "test") else "train"
    ds = datasets.DTD(root, split=tv_split, transform=None, download=download)
    return ds, list(ds.classes)


def _make_eurosat(split: str, root: str, download: bool):
    # torchvision >= 0.13 supports split; fall back to full dataset + manual split
    try:
        tv_split = split if split in ("train", "val", "test") else "train"
        ds = datasets.EuroSAT(root, split=tv_split, transform=None, download=download)
        labels = _extract_labels(ds)
        return ds, _EUROSAT_CLASS_NAMES, labels
    except TypeError:
        # Older torchvision: no split param — do manual stratified split
        ds_full = datasets.EuroSAT(root, transform=None, download=download)
        all_labels = _extract_labels(ds_full)
        train_idx, test_idx = _stratified_split(all_labels)
        chosen_idx = train_idx if split == "train" else test_idx
        ds = Subset(ds_full, chosen_idx)
        labels = [all_labels[i] for i in chosen_idx]
        return ds, _EUROSAT_CLASS_NAMES, labels


def _make_gtsrb(split: str, root: str, download: bool):
    tv_split = "train" if split == "train" else "test"
    ds = datasets.GTSRB(root, split=tv_split, transform=None, download=download)
    return ds, _GTSRB_CLASS_NAMES


def _make_stanford_cars(split: str, root: str, download: bool):
    tv_split = "train" if split == "train" else "test"
    try:
        ds = datasets.StanfordCars(root, split=tv_split, transform=None, download=download)
    except RuntimeError as e:
        raise RuntimeError(
            f"StanfordCars download failed ({e}). Download manually from "
            "https://ai.stanford.edu/~jkrause/cars/car_dataset.html and place "
            f"in {root}/stanford_cars/"
        ) from e
    return ds, list(ds.classes)


def _make_caltech101(split: str, root: str, download: bool):
    # No official split — do stratified 80/20
    ds_full = datasets.Caltech101(root, transform=None, download=download)
    class_names = list(ds_full.categories)
    all_labels = [ds_full.y[i] for i in range(len(ds_full))]
    train_idx, test_idx = _stratified_split(all_labels)
    chosen_idx = train_idx if split == "train" else test_idx
    ds = Subset(ds_full, chosen_idx)
    labels = [all_labels[i] for i in chosen_idx]
    return ds, class_names, labels


def _make_oxford_pets(split: str, root: str, download: bool):
    tv_split = "trainval" if split == "train" else "test"
    ds = datasets.OxfordIIITPet(root, split=tv_split, transform=None, download=download)
    return ds, list(ds.classes)


def _make_flowers102(split: str, root: str, download: bool):
    tv_split = split if split in ("train", "val", "test") else "train"
    ds = datasets.Flowers102(root, split=tv_split, transform=None, download=download)
    return ds, _FLOWERS102_CLASS_NAMES


def _make_food101(split: str, root: str, download: bool):
    tv_split = "train" if split == "train" else "test"
    ds = datasets.Food101(root, split=tv_split, transform=None, download=download)
    return ds, list(ds.classes)


def _make_fgvc_aircraft(split: str, root: str, download: bool):
    tv_split = "train" if split == "train" else "test"
    ds = datasets.FGVCAircraft(root, split=tv_split, transform=None, download=download)
    return ds, list(ds.classes)


def _make_sun397(split: str, root: str, download: bool):
    # No official split — do stratified 80/20
    ds_full = datasets.SUN397(root, transform=None, download=download)
    class_names = list(ds_full.classes)
    all_labels = _extract_labels(ds_full)
    train_idx, test_idx = _stratified_split(all_labels)
    chosen_idx = train_idx if split == "train" else test_idx
    ds = Subset(ds_full, chosen_idx)
    labels = [all_labels[i] for i in chosen_idx]
    return ds, class_names, labels


def _make_imagenet(split: str, root: str, download: bool):
    imagenet_root = os.path.join(root, "imagenet")
    if not os.path.isdir(imagenet_root):
        raise FileNotFoundError(
            f"ImageNet not found at {imagenet_root}.\n"
            "Download ILSVRC2012 from https://image-net.org/ and place the "
            "train/ and val/ directories inside data/imagenet/."
        )
    tv_split = "train" if split == "train" else "val"
    ds = datasets.ImageNet(imagenet_root, split=tv_split, transform=None)
    return ds, list(ds.classes)


def _make_resisc45(split: str, root: str, download: bool):
    resisc_root = os.path.join(root, "resisc45")
    if not os.path.isdir(resisc_root):
        raise FileNotFoundError(
            f"RESISC45 not found at {resisc_root}.\n"
            "Download NWPU-RESISC45 and place the class subdirectories "
            "inside data/resisc45/."
        )
    ds_full = _FolderDataset(resisc_root)
    class_names = ds_full.classes
    all_labels = [s[1] for s in ds_full.samples]
    train_idx, test_idx = _stratified_split(all_labels)
    chosen_idx = train_idx if split == "train" else test_idx
    ds = Subset(ds_full, chosen_idx)
    labels = [all_labels[i] for i in chosen_idx]
    return ds, class_names, labels


def _make_ucf101(split: str, root: str, download: bool):
    ucf_root = os.path.join(root, "ucf101")
    if not os.path.isdir(ucf_root):
        raise FileNotFoundError(
            f"UCF101 not found at {ucf_root}.\n"
            "Download from https://www.crcv.ucf.edu/data/UCF101.php and place "
            "one frame per video (or use middle-frame extraction) under "
            "data/ucf101/{ActionClass}/frame.jpg."
        )
    ds_full = _FolderDataset(ucf_root)
    class_names = ds_full.classes
    all_labels = [s[1] for s in ds_full.samples]
    train_idx, test_idx = _stratified_split(all_labels)
    chosen_idx = train_idx if split == "train" else test_idx
    ds = Subset(ds_full, chosen_idx)
    labels = [all_labels[i] for i in chosen_idx]
    return ds, class_names, labels


# ---------------------------------------------------------------------------
# Registry: maps dataset name -> factory callable
# ---------------------------------------------------------------------------

_FACTORY = {
    "cifar10":       _make_cifar10,
    "cifar100":      _make_cifar100,
    "mnist":         _make_mnist,
    "svhn":          _make_svhn,
    "dtd":           _make_dtd,
    "eurosat":       _make_eurosat,
    "gtsrb":         _make_gtsrb,
    "stanford_cars": _make_stanford_cars,
    "caltech101":    _make_caltech101,
    "oxford_pets":   _make_oxford_pets,
    "flowers102":    _make_flowers102,
    "food101":       _make_food101,
    "fgvc_aircraft": _make_fgvc_aircraft,
    "sun397":        _make_sun397,
    "imagenet":      _make_imagenet,
    "resisc45":      _make_resisc45,
    "ucf101":        _make_ucf101,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_dataset(
    name: str,
    split: str = "train",
    root: str = "./data",
    download: bool = True,
    transform=None,
    shots: Optional[int] = None,
    model_name: str = "clip",
) -> WrappedDataset:
    """Load a dataset by name and return a WrappedDataset.

    Args:
        name:       Dataset identifier (see module docstring for full list).
        split:      'train', 'val', or 'test'.
        root:       Root directory where datasets are stored / downloaded.
        download:   Auto-download if supported and not already present.
        transform:  torchvision transform to apply to each PIL image.
                    Defaults to the standard test transform for `model_name`.
        shots:      If set, subsample to at most this many images per class.
        model_name: Used to pick the default normalisation stats when
                    transform=None ('clip', 'dinov2', 'mae', 'flava').

    Returns:
        A WrappedDataset with .num_classes, .class_names, .labels attributes.
    """
    name = name.lower()
    if name not in _FACTORY:
        raise ValueError(
            f"Unknown dataset '{name}'. "
            f"Choose from: {sorted(_FACTORY.keys())}"
        )

    # Call the factory; result may be (base_ds, class_names) or
    # (base_ds, class_names, labels) for datasets that need manual splits.
    result = _FACTORY[name](split, root, download)
    if len(result) == 3:
        base_ds, class_names, labels = result
    else:
        base_ds, class_names = result
        labels = _extract_labels(base_ds)

    # Apply default transform when none supplied
    if transform is None:
        from datasets.transforms import get_transforms
        t_split = "train" if split == "train" else "test"
        transform = get_transforms(t_split, model_name)

    wrapped = WrappedDataset(base_ds, class_names, labels, transform)

    if shots is not None:
        wrapped = _subsample_shots(wrapped, shots)

    return wrapped


def get_fewshot_dataset(
    name: str,
    shots_per_class: int,
    split: str = "train",
    root: str = "./data",
    seed: int = 0,
    model_name: str = "clip",
) -> WrappedDataset:
    """Return a dataset with exactly shots_per_class images per class.

    Args:
        name:            Dataset name.
        shots_per_class: K shots to keep per class (K=1, 2, 4, 8, 16, …).
        split:           'train' or 'test'.
        root:            Root data directory.
        seed:            Random seed for reproducible shot selection.
        model_name:      Normalisation stats to use for the default transform.

    Returns:
        WrappedDataset with ≤ shots_per_class samples per class.
    """
    ds = get_dataset(name, split=split, root=root, model_name=model_name)
    return _subsample_shots(ds, shots_per_class, seed=seed)


def get_base_new_split(
    name: str,
    root: str = "./data",
) -> Tuple[List[int], List[int]]:
    """Split classes 50/50 following the Zhou et al. 2022b base-to-new protocol.

    Classes are sorted alphabetically; the first half becomes 'base' and the
    second half becomes 'new'.

    Args:
        name: Dataset name.
        root: Root data directory (used only to read class names).

    Returns:
        base_class_indices: indices into dataset.class_names for base classes.
        new_class_indices:  indices into dataset.class_names for new classes.
    """
    ds = get_dataset(name, split="train", root=root)
    original_names = ds.class_names

    # Sort alphabetically to get a deterministic split
    sorted_names = sorted(original_names)
    mid = len(sorted_names) // 2
    base_names = set(sorted_names[:mid])
    new_names = set(sorted_names[mid:])

    base_indices = [i for i, n in enumerate(original_names) if n in base_names]
    new_indices = [i for i, n in enumerate(original_names) if n in new_names]

    return base_indices, new_indices
