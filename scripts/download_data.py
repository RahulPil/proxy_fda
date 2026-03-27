"""Script to download and prepare all datasets.

Auto-downloads datasets available via torchvision to data/:
  cifar10, cifar100, mnist, svhn, dtd, flowers102, food101,
  eurosat, caltech101, oxford_pets, fgvc_aircraft, sun397

Prints manual download instructions for:
  gtsrb    — https://benchmark.ini.rub.de/
  resisc45 — NWPU-RESISC45 via OneDrive
  ucf101   — https://www.crcv.ucf.edu/data/UCF101.php
  imagenet — https://image-net.org/ (ILSVRC2012)
  cars     — torchvision.datasets.StanfordCars (may need manual download)

Usage:
  python scripts/download_data.py --datasets cifar10,cifar100,dtd,eurosat
  python scripts/download_data.py --all   # downloads all auto-available datasets
  python scripts/download_data.py --instructions  # prints manual download info only

Arguments:
  --datasets    Comma-separated list of datasets to download
  --all         Download all auto-available datasets
  --data_dir    Root data directory (default: ./data)
  --instructions  Only print manual download instructions, don't download
"""
