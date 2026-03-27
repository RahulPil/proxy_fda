# Phase 6: Trainers, Evaluation, Scripts

**⚠️ Everything in this phase requires real models and datasets. SERVER ONLY.**

## trainers/endtoend_trainer.py

```python
class EndToEndTrainer:
    """End-to-end fine-tuning with optional Proxy-FDA regularization.
    
    Supported methods: 'naive', 'lpft', 'l2sp', 'ldifs', 'fda', 'proxy_fda'
    """
```

**__init__(config):**
1. Load pre-trained CLIP model → create frozen copy (model_pt) and trainable copy (model_ft)
2. Initialize classification head:
   - 'naive': ZeroShotHead
   - All others: LinearProbeHead (train LP on frozen features first)
3. Create loss module based on `config.method`:
   - 'proxy_fda' → ProxyFDALoss
   - 'fda' → ProxyFDALoss(fda_only=True)
   - 'ldifs' → LDIFS
   - 'l2sp' → L2SP
   - 'naive'/'lpft' → None (no regularization)
4. Optimizer: SGD(momentum=0.9, weight_decay=1e-4) over:
   - model_ft parameters
   - loss module parameters (tau, b, proxy generator) if applicable
5. Cosine LR scheduler
6. HardClassMiner (for fda/proxy_fda methods)
7. ClassBalancedBatchSampler

**train_epoch(epoch):**
```python
# Re-mine hard classes at start of each epoch (fda/proxy_fda only)
if self.miner:
    hard_classes = self.miner.mine()
    self.sampler.set_class_indices(hard_classes)

for batch_images, batch_labels in self.dataloader:
    # Forward through BOTH models
    with torch.no_grad():
        features_pt = self.model_pt(batch_images, return_features=True)[0]
    features_ft, logits_ft = self.model_ft(batch_images, return_features=True)
    
    # Task loss
    task_loss = F.cross_entropy(logits_ft, batch_labels)
    
    # Regularization loss
    if self.method == 'proxy_fda' or self.method == 'fda':
        reg_loss, metrics = self.loss_fn(features_pt, features_ft)
    elif self.method == 'ldifs':
        reg_loss = self.loss_fn(features_ft, features_pt)
    elif self.method == 'l2sp':
        reg_loss = self.loss_fn(self.model_ft, self.model_pt)
    else:
        reg_loss = 0.0
    
    total_loss = task_loss + self.config.lambda_reg * reg_loss
    
    self.optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]['params'], max_norm=1.0)
    self.optimizer.step()
    self.scheduler.step()
```

**evaluate(eval_dataset_names):**
- Compute ALP on fine-tuning dataset's test set (direct accuracy with the trained head)
- For each other dataset: compute ΔLP using metrics/forgetting.py
- Cache pre-trained ALP values in `results/cache/pretrained_alp.json`
- Log all metrics via utils/logging_utils.py

## trainers/fewshot_trainer.py

Similar to EndToEndTrainer but:
- Image encoder stays FROZEN; only prompt parameters are trained
- Uses prompt learner module (CoOp etc.) from models/prompt_learners.py
- Different evaluation: base-to-new with ABase, ANew, ΔNew, AH
- Runs 3 seeds and averages

## trainers/continual_trainer.py

Wraps EndToEndTrainer for sequential multi-task learning:
- Frozen reference model is ALWAYS the original pre-trained model (never changes)
- After each task, evaluate on all tasks in the sequence + 6 other datasets
- Pass model state from task_i to task_{i+1}

## scripts/train_endtoend.py

```python
"""
Usage:
  python scripts/train_endtoend.py --config configs/endtoend/eurosat.yaml --method proxy_fda
  python scripts/train_endtoend.py --config configs/endtoend/cifar10.yaml --method naive
  python scripts/train_endtoend.py --config configs/endtoend/imagenet.yaml --method fda --lr 1e-4
"""
```

## scripts/evaluate.py

```python
"""
Usage:
  # Cache pre-trained ALP (do this ONCE)
  python scripts/evaluate.py --cache_pretrained --arch ViT-B/32
  
  # Evaluate a checkpoint
  python scripts/evaluate.py --checkpoint results/eurosat_proxy_fda/best.pt --eval_datasets all
"""
```

## scripts/run_experiments.py

Master script that launches all runs for a given table:
```python
"""
Usage:
  python scripts/run_experiments.py --experiment table1 --gpus 0,1,2,3
  python scripts/run_experiments.py --experiment table2 --gpus 0,1,2,3,4,5,6,7
"""
```
- Launches one process per GPU, queues experiments
- Tracks completed runs in `results/progress.json`
- Generates LaTeX tables matching paper format

## Hyperparameters for End-to-End (Table 1, CLIP ViT-B/32)

| Dataset | Epochs | LR | λ (start sweep) |
|---------|--------|----|-----------------|
| Cars | 30 | 1e-3 | 1.0 |
| CIFAR-10 | 10 | 1e-3 | 1.0 |
| CIFAR-100 | 10 | 1e-3 | 1.0 |
| DTD | 30 | 1e-3 | 1.0 |
| EuroSAT | 10 | 1e-3 | 1.0 |
| GTSRB | 10 | 1e-3 | 1.0 |
| MNIST | 5 | 1e-3 | 1.0 |
| RESISC45 | 15 | 1e-3 | 1.0 |
| SVHN | 10 | 1e-3 | 1.0 |
| ImageNet | 10 | 1e-4 | 1.0 |

All: SGD, momentum=0.9, weight_decay=1e-4, cosine LR, batch B=64 (m=16, n=4).
Sweep λ ∈ {0.1, 0.5, 1.0, 2.0, 5.0} on 10% val split.
Sweep K ∈ {4, 8, 12, 16} per dataset.

## Metrics Implementation

**metrics/forgetting.py** — `compute_alp(model, dataset, feature_dim, num_classes, device)`:
- Extract ALL train features (no_grad)
- Train nn.Linear: SGD lr=0.1, momentum=0.9, no weight_decay, 100 epochs, batch 256, cosine schedule
- Return test accuracy

**Cache strategy:** Pre-trained ALP values never change. Compute once, save to JSON, load forever after.

**metrics/otdd.py** — expensive, only for Figure 3:
- K-Means with 10 clusters per class for pseudo-labels
- Subsample 1000 features per distribution
- Use POT library for Wasserstein distance

**metrics/l2_distance.py** — trivial: `mean(||f_pt - f_ft||_2)`

## Time Estimates (H200)

| Run | Time |
|-----|------|
| CIFAR-10 single method | ~15 min |
| ImageNet single method | ~3 hours |
| LP evaluation per dataset | ~15 min |
| Full Table 1 (60 runs) | ~36 hours (8 GPU parallel) |
| Full Table 2 (396 runs) | ~5 days (8 GPU parallel) |
| OTDD per checkpoint | ~30 min |
