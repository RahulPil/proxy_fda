"""Data augmentation and preprocessing pipelines for Proxy-FDA.

Provides get_transforms(split, model_name) returning a torchvision transform
pipeline appropriate for the given model and split (train/test/val).

Normalization stats per model:
  clip    — mean=[0.48145466, 0.4578275,  0.40821073]
             std =[0.26862954, 0.26130258, 0.27577711]
  dinov2  — ImageNet stats: mean=[0.485, 0.456, 0.406]
                             std =[0.229, 0.224, 0.225]
  mae     — ImageNet stats (same as DINOv2)
  flava   — ImageNet stats (same as DINOv2)

Train pipeline: RandomResizedCrop(224) + RandomHorizontalFlip + ToTensor + Normalize
Test pipeline:  Resize(256) + CenterCrop(224) + ToTensor + Normalize
"""

from torchvision import transforms


# Normalization statistics per model family
_NORM_STATS = {
    "clip": {
        "mean": [0.48145466, 0.4578275, 0.40821073],
        "std":  [0.26862954, 0.26130258, 0.27577711],
    },
    "dinov2": {
        "mean": [0.485, 0.456, 0.406],
        "std":  [0.229, 0.224, 0.225],
    },
    "mae": {
        "mean": [0.485, 0.456, 0.406],
        "std":  [0.229, 0.224, 0.225],
    },
    "flava": {
        "mean": [0.485, 0.456, 0.406],
        "std":  [0.229, 0.224, 0.225],
    },
}

# Default image size for all models
_DEFAULT_IMAGE_SIZE = 224


def get_transforms(split: str, model_name: str = "clip", image_size: int = _DEFAULT_IMAGE_SIZE):
    """Return the appropriate transform pipeline for the given split and model.

    Args:
        split:      One of 'train', 'test', or 'val'.
        model_name: One of 'clip', 'dinov2', 'mae', 'flava'.
                    Controls which normalization statistics are used.
        image_size: Target spatial resolution (default 224).

    Returns:
        A torchvision.transforms.Compose pipeline.

    Raises:
        ValueError: If model_name or split is not recognised.
    """
    model_key = model_name.lower()
    if model_key not in _NORM_STATS:
        raise ValueError(
            f"Unknown model_name '{model_name}'. "
            f"Expected one of: {list(_NORM_STATS.keys())}"
        )

    stats = _NORM_STATS[model_key]
    normalize = transforms.Normalize(mean=stats["mean"], std=stats["std"])

    if split == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.08, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
    elif split in ("test", "val"):
        # Resize slightly larger, then center-crop to exact size
        resize_size = int(image_size * (256 / 224))  # 256 when image_size=224
        return transforms.Compose([
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        raise ValueError(f"Unknown split '{split}'. Expected one of: 'train', 'test', 'val'.")


def get_norm_stats(model_name: str = "clip"):
    """Return (mean, std) normalization statistics for the given model.

    Useful when you need to de-normalise images for visualisation.
    """
    model_key = model_name.lower()
    if model_key not in _NORM_STATS:
        raise ValueError(
            f"Unknown model_name '{model_name}'. "
            f"Expected one of: {list(_NORM_STATS.keys())}"
        )
    stats = _NORM_STATS[model_key]
    return stats["mean"], stats["std"]
