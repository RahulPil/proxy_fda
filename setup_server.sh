#!/bin/bash
set -e

echo "Setting up proxy-fda on server..."

# Create conda env if it doesn't exist
if ! conda info --envs | grep -q proxy-fda; then
    conda create -n proxy-fda python=3.10 -y
fi

eval "$(conda shell.bash hook)"
conda activate proxy-fda

# Install PyTorch with CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install everything else
pip install open_clip_torch transformers timm scipy scikit-learn numpy pyyaml wandb tqdm pot pillow matplotlib

# Verify GPU
python -c "
import torch
print(f'PyTorch {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU count: {torch.cuda.device_count()}')
else:
    print('WARNING: CUDA not available!')
    exit(1)
import open_clip
print(f'open_clip {open_clip.__version__}')
print('All imports OK')
"

# Create data directories
mkdir -p data checkpoints results results/cache

echo "Done. Run: python scripts/train_endtoend.py --config configs/endtoend/cifar10.yaml --method proxy_fda"
