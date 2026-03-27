# Phase 0: Environment & Project Skeleton

## Environment Strategy

**Target the H200 server from the start.** The conda env and requirements target CUDA. On your MacBook, `pip install torch` will just install the CPU version automatically since CUDA isn't available — PyTorch handles this gracefully. No special laptop config needed.

## Setup (works on both laptop and server)

```bash
conda create -n proxy-fda python=3.10 -y
conda activate proxy-fda
pip install torch torchvision
pip install open_clip_torch transformers timm scipy scikit-learn numpy pyyaml wandb tqdm pot pillow matplotlib
```

On MacBook this installs CPU PyTorch. On the server with CUDA it installs GPU PyTorch. Same commands, no branching.

If the server needs a specific CUDA version, add this to `setup_server.sh` (see below).

## requirements.txt

```
torch>=2.0
torchvision>=0.15
open_clip_torch>=2.20.0
transformers>=4.30.0
timm>=0.9.0
scipy
scikit-learn
numpy
pyyaml
wandb
tqdm
pot
pillow
matplotlib
```

## setup_server.sh

Create this script so you can just `bash setup_server.sh` on the H200 server and everything works:

```bash
#!/bin/bash
set -e

echo "Setting up proxy-fda on server..."

# Create conda env if it doesn't exist
if ! conda info --envs | grep -q proxy-fda; then
    conda create -n proxy-fda python=3.10 -y
fi

eval "$(conda shell.bash hook)"
conda activate proxy-fda

# Install PyTorch with CUDA (adjust cu121/cu124 to match your server CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install everything else
pip install -r requirements.txt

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
"

# Create data directories
mkdir -p data checkpoints results results/cache

echo "Done. Run: python scripts/train_endtoend.py --config configs/endtoend/cifar10.yaml --method proxy_fda"
```

## Directory Structure

Create all directories with empty `__init__.py` files. Every `.py` placeholder should have a module docstring. Create `.gitignore` ignoring `data/`, `checkpoints/`, `results/`, `wandb/`, `__pycache__`, `*.pyc`.

## Verify (laptop)

```bash
python -c "import torch; import open_clip; print('OK')"
```
