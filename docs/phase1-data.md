# Phase 1: Datasets, Transforms, Batch Sampling

## datasets/transforms.py

CLIP preprocessing:
- Train: `RandomResizedCrop(224)` + `RandomHorizontalFlip` + Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
- Test: `Resize(256)` + `CenterCrop(224)` + same Normalize
- Provide `get_transforms(split, model_name)` — different models may have different stats (DINOv2 uses ImageNet stats, CLIP uses its own)

## datasets/dataset_registry.py

`get_dataset(name, split, root='./data', download=True, transform=None, shots=None)` function supporting:

**Auto-downloadable via torchvision:**
cifar10, cifar100, mnist, svhn, dtd, eurosat, gtsrb (GTSRB), stanford_cars, caltech101, oxford_pets (OxfordIIITPet), flowers102, food101, fgvc_aircraft, sun397

**Manual download needed:**
- imagenet: ILSVRC2012 from image-net.org
- resisc45: NWPU-RESISC45 — provide custom Dataset class expecting `data/resisc45/`
- ucf101: from crcv.ucf.edu — provide custom Dataset class expecting `data/ucf101/`

Each dataset must:
- Return `(image_tensor, label_int)` tuples
- Expose `.num_classes` and `.class_names` attributes
- Handle train/test splits correctly

**Few-shot support:**
- `get_fewshot_dataset(name, shots_per_class, split='train', seed=0)` — subsample K shots per class
- `get_base_new_split(name)` — split classes 50/50 (first half alphabetically = base, second half = new) following Zhou et al. 2022b

## datasets/batch_sampler.py

`ClassBalancedBatchSampler(dataset_labels, m=16, n=4, class_indices=None)`:
- Proper `torch.utils.data.Sampler` subclass for use with DataLoader
- Each batch: exactly m classes, n samples per class, B = m*n = 64
- `class_indices` param restricts which classes to sample from (for hard class mining integration)
- When a class has fewer than n samples, resample with replacement
- Random class selection by default (hard mining plugs in later)

## Verification (laptop-safe 🖥️)

```python
# Test transforms
from datasets.transforms import get_transforms
from PIL import Image
import torch
t = get_transforms('train', 'clip')
img = Image.new('RGB', (256, 256))
tensor = t(img)
assert tensor.shape == (3, 224, 224)

# Test dataset (CIFAR-10 only, ~170MB download)
from datasets.dataset_registry import get_dataset
ds = get_dataset('cifar10', split='train')
assert ds.num_classes == 10
img, label = ds[0]
assert img.shape == (3, 224, 224)

# Test batch sampler
from datasets.batch_sampler import ClassBalancedBatchSampler
labels = [i % 100 for i in range(5000)]  # mock 100 classes
sampler = ClassBalancedBatchSampler(labels, m=16, n=4)
batch_indices = next(iter(sampler))
assert len(batch_indices) == 64
# Verify 16 unique classes
batch_labels = [labels[i] for i in batch_indices]
assert len(set(batch_labels)) == 16
```
