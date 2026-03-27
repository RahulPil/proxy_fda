# Proxy-FDA: Claude Code Prompt Sequence

Copy-paste these prompts into Claude Code in order.
Wait for each to finish and verify before moving to the next.

Model guidance:
- **Sonnet**: Scaffolding, configs, data loading, simple utilities, boilerplate
- **Opus**: Core math (FDA loss, proxy generator, proxy learning), integration, trainers with complex logic

---

## PROMPT 0: Environment Setup
**Model: Sonnet**

```
Read docs/phase0-setup.md. Set up this project:
1. Create a conda environment called proxy-fda with Python 3.10
2. Install all dependencies: torch, torchvision, open_clip_torch, transformers, timm, scipy, scikit-learn, numpy, pyyaml, wandb, tqdm, pot (Python Optimal Transport), pillow, matplotlib. Just use plain "pip install torch torchvision" — on my MacBook it'll install CPU automatically, on our GPU server it'll pick up CUDA.
3. Create requirements.txt with all dependencies
4. Create setup_server.sh — a bash script for our H200 lab server that installs PyTorch with CUDA 12.1 and verifies GPU access. This way I can just "bash setup_server.sh" on the server and everything works.
5. Verify torch and open_clip import correctly
```

---

## PROMPT 1: Project Skeleton
**Model: Sonnet**

```
Read CLAUDE.md in this repo. Create the full directory structure for the proxy-fda project as described, with empty __init__.py files in every Python package. Don't implement anything yet — just create all the directories, empty __init__.py files, and placeholder files with docstrings describing what each module will do (based on CLAUDE.md). Also create a .gitignore for Python/PyTorch projects that ignores data/, checkpoints/, results/, wandb/, __pycache__, *.pyc, and .eggs.
```

---

## PROMPT 2: Data Transforms
**Model: Sonnet**

```
Read docs/phase1-data.md. Implement datasets/transforms.py with:
1. CLIP preprocessing transforms (train and test) — resize 224, center crop, normalize with CLIP stats mean=[0.48145466, 0.4578275, 0.40821073] std=[0.26862954, 0.26130258, 0.27577711]
2. Training augmentation: RandomResizedCrop(224) + RandomHorizontalFlip + normalize
3. Test: Resize(256) + CenterCrop(224) + normalize
4. A get_transforms(split, model_name) function that returns the right transform
5. Support for different models (CLIP, DINOv2, MAE) which may have different normalization stats

Test it locally by applying transforms to a random PIL image and verifying output tensor shapes.
```

---

## PROMPT 3: Dataset Registry
**Model: Sonnet**

```
Read docs/phase1-data.md. Implement datasets/dataset_registry.py with:

1. A get_dataset(name, split, root='./data', download=True, transform=None, shots=None) function
2. Support all datasets: cifar10, cifar100, mnist, svhn, dtd, eurosat, gtsrb, stanford_cars, imagenet, resisc45, caltech101, oxford_pets, flowers102, food101, fgvc_aircraft, sun397, ucf101
3. Use torchvision.datasets where available. For datasets not in torchvision (gtsrb — actually it IS in torchvision as GTSRB, resisc45, ucf101), provide a custom dataset class that expects data in data/{name}/ and prints download instructions if missing.
4. Each dataset must return (image_tensor, label_int) and expose .num_classes and .class_names
5. For few-shot: a get_fewshot_dataset() that takes shots_per_class and returns a subset
6. For base-to-new split: a get_base_new_split(name) that splits classes 50/50 following Zhou et al. 2022b protocol — first half alphabetically = base, second half = new

Test with CIFAR-10 only (it's small enough to download on laptop): load train and test splits, verify num_classes=10, verify a sample has correct shape.
```

---

## PROMPT 4: Batch Sampler
**Model: Sonnet**

```
Read docs/phase1-data.md. Implement datasets/batch_sampler.py with:

1. ClassBalancedBatchSampler: given a dataset with labels, sample m classes with n samples each per batch (default m=16, n=4, B=64). Must be a proper torch Sampler that works with DataLoader.
2. When a class has fewer than n samples (few-shot case), resample with replacement to get n samples.
3. The sampler should accept an optional class_indices argument to restrict which m classes to sample (this is where hard class mining will plug in later).
4. A simple random version first — hard class mining integration comes later.

Test locally with a mock dataset of 100 classes, 50 samples each. Verify each batch has exactly m=16 unique classes with n=4 samples each. Verify batch size = 64.
```

---

## PROMPT 5: CLIP Model Wrapper
**Model: Opus**

```
Read docs/phase2-models.md. Implement models/clip_wrapper.py and models/linear_head.py:

models/clip_wrapper.py:
1. CLIPVisionWrapper that wraps CLIP's image encoder for fine-tuning
2. Constructor takes arch ('ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'RN50') and pretrained source
3. from_pretrained() classmethod loads real CLIP via open_clip
4. from_encoder() classmethod wraps any nn.Module (for mock testing)
5. forward(x, return_features=True) returns (features, logits) or just logits
6. Features come from the vision encoder BEFORE any projection head
7. set_head(head) to swap the classification head
8. get_frozen_copy() returns a deepcopy with all params frozen (requires_grad=False)
9. The frozen copy and trainable copy must be separate objects — modifying one must not affect the other

models/linear_head.py:
1. LinearHead: simple nn.Linear(feature_dim, num_classes)
2. ZeroShotHead: initialize weights from CLIP text encoder applied to class names using prompt templates like "a photo of a {class_name}"
3. LinearProbeHead: train a linear probe on frozen features and return the trained head
4. train_linear_probe(frozen_model, train_loader, feature_dim, num_classes, epochs=100, lr=0.1) function

CRITICAL: Design CLIPVisionWrapper so I can test it on my MacBook with from_encoder() using a tiny mock, without downloading CLIP weights. The real from_pretrained() path will work on both laptop and server — just slower on CPU. All code must be device-agnostic: use x.device or torch.device('cuda' if torch.cuda.is_available() else 'cpu'), never hardcode 'cuda'.

Test with a mock encoder: verify forward pass shapes, verify get_frozen_copy() produces independent parameters, verify set_head() works.
```

---

## PROMPT 6: kNN Utility
**Model: Sonnet**

```
Read docs/phase3-fda.md. Implement utils/knn.py:

1. compute_knn_graph(features, K) function:
   - Input: features [B, d] tensor (pre-trained features for a batch)
   - Compute pairwise cosine similarity matrix [B, B]
   - For each sample i, find top-K most similar samples (EXCLUDING self)
   - Return: neighbor_indices [B, K], sim_positive [B, K], sim_negative [B, B-K-1]
   - sim_positive[i] = cosine similarities between feature i and its K neighbors
   - sim_negative[i] = cosine similarities between feature i and all non-neighbors (excluding self)

2. partition_batch(features_finetuned, neighbor_indices):
   - Given fine-tuned features and neighbor indices (from pre-trained kNN), 
   - Return X_pos [B, K, d] and X_neg [B, B-K-1, d] for each sample

All operations should be batched (no Python for-loops over B). Use torch matrix operations.

Test: random features [64, 512], K=8. Verify shapes. Verify no self-loops. Verify sim values in [-1,1]. Verify neighbor_indices has no duplicates per row. Verify partition_batch returns correct subsets.
```

---

## PROMPT 7: FDA Loss ⭐ (core method)
**Model: Opus**

```
Read docs/phase3-fda.md carefully, specifically the FDA Loss section with Equation 2. This is a critical component. Implement losses/fda_loss.py:

The FDA loss for sample i is (Equation 2 from the paper):

L_FDA^i({X_i^+, X_i^-}, {w_hat_i^+, w_hat_i^-}) = 
  (1/(|X|-1)) * sum_{x_j in X, j!=i} log(1 + exp(w_ij * (-cos(x_i, x_j)/tau + b)))

where:
- w_ij = w_hat_ij (pre-trained cosine sim) if j is a neighbor (j in R_i) — POSITIVE weight for neighbors
- w_ij = -w_hat_ij (negated pre-trained cosine sim) if j is NOT a neighbor — NEGATIVE weight for non-neighbors
- tau and b are LEARNABLE nn.Parameters: tau init = log(10) ≈ 2.3026, b init = -10.0
- cos(x_i, x_j) is cosine similarity of FINE-TUNED features
- This is the Sigmoid loss from SigLIP (Zhai et al., 2023)

The class should:
1. Take fine-tuned features [B, d], neighbor indices [B, K], pre-trained similarities for positives [B, K] and negatives [B, B-K-1]
2. Compute per-sample FDA loss and return batch mean
3. tau and b must be registered as nn.Parameters (they get optimized)
4. Be fully vectorized — no for-loop over B

Key insight: for each sample i, the loss encourages:
- cos(x_i, x_j) to be HIGH when j is a neighbor (w_ij > 0 pushes toward alignment)
- cos(x_i, x_j) to be LOW when j is not a neighbor (w_ij < 0 pushes apart)
- The magnitude of w_ij controls how strongly each pair is pushed/pulled

Test thoroughly:
1. Verify loss is scalar, gradients flow to features AND to tau/b
2. Verify: when fine-tuned features perfectly match pre-trained structure, loss should be low
3. Verify: when fine-tuned features are random, loss should be higher
4. Verify sign convention: create a case where neighbors have high cosine sim and non-neighbors have low — loss should be lower than the reverse
```

---

## PROMPT 8: Proxy Generator ⭐ (core method)
**Model: Opus**

```
Read docs/phase4-proxy-fda.md, the Proxy Generator section. Also read the paper's Appendix B if you can access the PDF. Implement losses/proxy_generator.py:

Architecture (Figure 6 from the paper):
1. Input: X_pos [batch, d, K] (positive/neighbor features) and X_neg [batch, d, B-K-1] (negative features)
   Plus their pre-trained similarities: sim_pos [batch, K] and sim_neg [batch, B-K-1]

2. Attention layer:
   - Concatenate X_pos and X_neg along the token dimension → [batch, d, B-1]
   - Apply multi-head self-attention WITH an attention mask
   - The mask prevents cross-set attention: positive tokens only attend to other positive tokens, negative tokens only attend to other negative tokens
   - This models global context WITHIN each set independently
   - Output: X_dot_pos [batch, d, K] and X_dot_neg [batch, d, B-K-1]

3. Learned pooling for positive proxies:
   - h_plus: Two 1D conv layers that map X_dot_pos → pooling weights S_pos [batch, K, n_p_pos]
   - Apply softmax over the K dimension (so weights sum to 1 per proxy)
   - P_pos = X_dot_pos @ S_pos → [batch, d, n_p_pos] (convex combination of features)
   - sim_est_pos = S_pos^T @ sim_pos → [batch, n_p_pos] (pooled similarity estimates)

4. Same for negative proxies with h_minus → P_neg, sim_est_neg
   - h_minus has different output channels: n_p_neg instead of n_p_pos

5. n_p_pos = max(1, int(s * K)), n_p_neg = max(1, int(s * (B - K - 1))), default s=0.4

Total parameter count should be approximately 23.6k. The architecture is intentionally lightweight.

Test:
1. Verify output shapes for P_pos, P_neg, sim_est_pos, sim_est_neg
2. Verify param count is roughly 23.6k (within 20-30k range)
3. Verify gradients flow through the entire generator
4. Verify pooling weights are valid (non-negative, sum to 1 per proxy) due to softmax
5. Verify attention mask correctly blocks cross-set attention
```

---

## PROMPT 9: Proxy Learning Loss
**Model: Opus**

```
Read docs/phase4-proxy-fda.md, the proxy learning loss section with Equations 3-4. Implement losses/proxy_learning_loss.py:

This loss trains the proxy generator online. It has two parts:

L_proxy = L_{P_pos} + L_{P_neg}

L_{P_pos} = (1/n_p_pos) * sum_j [ (1/|X|) * sum_{x_l in X} log(1 + exp(w_l * (-cos(p_j^+, x_l)/tau + b))) ]
            + alpha * L_var(P_pos)

For L_{P_pos}: w_l = +1 if x_l is a neighbor (in X_pos), w_l = -1 if x_l is a non-neighbor (in X_neg)
For L_{P_neg}: w_l is FLIPPED: -1 for neighbors, +1 for non-neighbors

L_var(P) = (1/d) * sum_{j=1}^{d} max(0, 1 - sqrt(Var(P[j, :]) + epsilon))
- This encourages high variance across proxies → diversity
- epsilon = 1e-8 for numerical stability
- alpha = 5.0 (fixed, not tuned)

The proxy learning loss should:
1. Take generated proxies P_pos [n_p_pos, d] and P_neg [n_p_neg, d]
2. Take all batch features X [B, d] and the neighbor mask (which indices are positive)
3. Share tau and b with the FDA loss (pass them in or share the module)
4. Return scalar loss

Test:
1. Verify loss is scalar, gradients flow to proxy features
2. Verify L_var is 0 when all proxies are identical (min diversity)
3. Verify L_var decreases as proxy variance increases
```

---

## PROMPT 10: Integrated Proxy-FDA Loss ⭐ (brings it all together)
**Model: Opus**

```
Read docs/phase4-proxy-fda.md, the Integrated Proxy-FDA section. Implement losses/proxy_fda_loss.py:

This module orchestrates everything:

L = (1/B) * sum_i (L_task^i + lambda * L_Proxy-FDA^i)

The forward pass for the regularization term:
1. Accept pre-trained features x_pt [B, d] (from frozen model) and fine-tuned features x_ft [B, d]
2. Compute kNN graph from x_pt using utils/knn.py → neighbor_indices, sim_pos, sim_neg
3. Partition x_ft using neighbor_indices → X_pos_ft, X_neg_ft for each sample
4. Generate proxies: self.proxy_generator(X_pos_ft, X_neg_ft, sim_pos, sim_neg) → P_pos, P_neg, sim_est_pos, sim_est_neg
5. Concatenate real + proxy features: [X_pos_ft, P_pos] and [X_neg_ft, P_neg]
6. Concatenate real + proxy similarities: [sim_pos, sim_est_pos] and [sim_neg, sim_est_neg]
7. Compute FDA loss on the augmented sets
8. Compute proxy learning loss (to train the generator)
9. Return total_loss = fda_loss + proxy_learning_loss, plus a dict of individual loss values for logging

The class should:
- Own the FDALoss, ProxyGenerator, and ProxyLearningLoss as submodules
- Share tau and b between FDALoss and ProxyLearningLoss
- Accept K, batch_size, s, alpha as constructor args
- Have a forward(x_pretrained, x_finetuned) → (loss, metrics_dict) interface
- Also support an fda_only mode (no proxies) by skipping steps 4-6, for ablation

Test with random [64, 512] tensors:
1. Full forward-backward pass works
2. All parameters get gradients (proxy generator params, tau, b)
3. fda_only mode produces different (lower) loss than full Proxy-FDA
4. Loss is finite and reasonable (not NaN or huge)
```

---

## PROMPT 11: Hard Class Mining
**Model: Sonnet**

```
Read docs/phase5-mining-baselines.md, the hard class mining section. Implement utils/hard_class_mining.py:

Algorithm:
1. Input: pre-trained model, fine-tuned model, dataset, m (classes to select), n (samples per class), C (candidate pool size, default 128)
2. Randomly sample C classes from the dataset; for each, randomly sample n examples
3. Extract features using BOTH pre-trained and fine-tuned models (forward pass)
4. Pick a random seed class from the C candidates
5. Greedily add the class whose samples have the LARGEST sum of FDA loss (Eq. 2, with K=n) relative to already-selected classes' samples
6. Repeat step 5 until m classes are selected
7. Return the selected class indices

Design it as a callable class HardClassMiner:
- __init__(self, model_pretrained, model_finetuned, dataset, m=16, n=4, C=128, device='cpu')
- mine() → list of m class indices
- The mining should be done with torch.no_grad() since it's just for batch construction

Also provide a simple fallback: RandomClassMiner that just picks m random classes (for testing/baseline).

Test the logic with mock models (nn.Linear) and a small synthetic dataset. Verify it returns exactly m unique class indices. Verify the greedy selection actually picks classes that are similar (high FDA loss) — create a synthetic case where some classes have overlapping features and verify those get selected.
```

---

## PROMPT 12: Baseline Methods
**Model: Sonnet**

```
Read docs/phase5-mining-baselines.md, the baselines section. Implement losses/baselines.py with all baseline regularization methods:

1. L2SP (Li et al., 2018) — weight-space regularization:
   L_L2SP = lambda * sum(||theta - theta_hat||^2) over all model parameters
   - theta = fine-tuned weights, theta_hat = pre-trained weights (frozen copy)

2. LDIFS (Mukhoti et al., 2024) — point-wise feature regularization:
   L_LDIFS = lambda * (1/B) * sum_i ||f_theta(x_i) - f_theta_hat(x_i)||^2
   - Match individual feature vectors between pre-trained and fine-tuned models

3. WiSE-FT (Wortsman et al., 2022b) — NOT a training loss, it's a post-hoc method:
   theta_final = alpha * theta_pretrained + (1 - alpha) * theta_finetuned
   - Implement as a function: wise_ft(model_pt, model_ft, alpha) → merged model
   - alpha is tuned on validation

Each regularization loss should have the same interface:
- forward(model_finetuned, model_pretrained, features_ft=None, features_pt=None) → scalar loss
- L2SP only needs models, LDIFS needs features

Test each with mock models/features. Verify losses are non-negative scalars with gradients.
```

---

## PROMPT 13: Metrics
**Model: Sonnet**

```
Read docs/phase6-training.md, the metrics section. Implement metrics/:

metrics/l2_distance.py:
- compute_l2_distance(features_pt, features_ft) → scalar mean L2 distance
- Trivial, just implement it.

metrics/forgetting.py:
- compute_alp(model, dataset, feature_dim, num_classes, device, epochs=100, lr=0.1) → float accuracy
  This trains a linear probe on frozen features and returns test accuracy.
  Protocol: extract all features with torch.no_grad(), train nn.Linear with SGD momentum=0.9, cosine LR schedule, 100 epochs, batch 256.
- compute_delta_lp(model_ft, model_pt, dataset, feature_dim, num_classes, device) → float
  Just returns compute_alp(model_ft, ...) - compute_alp(model_pt, ...)
- Include a caching mechanism: save/load pre-trained ALP values to a JSON file so we don't recompute them every time.

metrics/otdd.py:
- compute_otdd(features_pt, labels_pt, features_ft, labels_ft, n_clusters=10, n_samples=1000) → float
- Process: K-Means clustering per class on each distribution → pseudo-labels, then compute Wasserstein distance using the POT library
- This is expensive. Accept n_samples to subsample features for tractability.
- Include a note that this is server-only and takes 20-60 minutes per computation.

Test l2_distance with random tensors. Test forgetting.py's caching logic (mock the actual training). Test otdd with tiny synthetic data (50 samples, 3 classes, 16-dim features) to verify the OT computation runs.
```

---

## PROMPT 14: Logging and Checkpointing Utilities
**Model: Sonnet**

```
Implement utils/logging_utils.py and utils/checkpoint.py:

utils/logging_utils.py:
- MetricsTracker class that tracks loss values, accuracies, and distances over training
- log_metrics(step, metrics_dict) — log to wandb if available, always log to console and CSV
- Support logging: task_loss, fda_loss, proxy_loss, total_loss, alp, delta_lp, l2_dist, otdd
- save_metrics(filepath) → save all tracked metrics to a CSV/JSON

utils/checkpoint.py:
- save_checkpoint(model, optimizer, proxy_generator, epoch, metrics, filepath)
- load_checkpoint(filepath, model, optimizer=None, proxy_generator=None) → epoch, metrics
- Save/load should handle the proxy generator and learnable tau/b parameters
- Also save the hard class mining state if applicable

Keep it simple. No over-engineering.
```

---

## PROMPT 15: Config System
**Model: Sonnet**

```
Read docs/phase6-training.md for hyperparameters and CLAUDE.md for shared config. Create all config YAML files:

configs/default.yaml — shared defaults (copy the YAML from Claude.md)

configs/endtoend/ — one YAML per dataset overriding defaults:
- cars.yaml, cifar10.yaml, cifar100.yaml, dtd.yaml, eurosat.yaml, gtsrb.yaml, mnist.yaml, resisc45.yaml, svhn.yaml, imagenet.yaml
- Each should specify: epochs, lr, dataset name, and any dataset-specific lambda values
- Use the hyperparameter table from Claude.md

configs/fewshot/base_to_new.yaml — few-shot prompt tuning config
- Include sub-configs per prompt method: coop, cocoop, vpt, maple, promptsrc
- Reference the prompt tuning hyperparameters table in Claude.md

configs/continual/three_task.yaml — continual learning config
- task_sequences: [[svhn, cifar10, resisc45], [svhn, cifar100, resisc45], [svhn, cars, resisc45]]

Also implement a simple config loading utility in utils/config.py:
- load_config(yaml_path) that merges with default.yaml
- Allow CLI overrides like --lr 1e-4 --epochs 5
```

---

## PROMPT 16: End-to-End Trainer ⭐
**Model: Opus**

```
Read docs/phase6-training.md thoroughly. Implement trainers/endtoend_trainer.py and scripts/train_endtoend.py:

trainers/endtoend_trainer.py — EndToEndTrainer class:

__init__(self, config):
- Load pre-trained model and create a FROZEN copy (model_pt) and a TRAINABLE copy (model_ft)
- Initialize classification head (LP init by default, zero-shot for naive baseline)
- Create ProxyFDALoss (or FDALoss, or baseline losses based on config.method)
- Set up optimizer: SGD with momentum 0.9, weight decay 1e-4
  - Optimizer must include model_ft params + proxy generator params + tau/b
- Set up cosine LR scheduler
- Set up HardClassMiner and ClassBalancedBatchSampler

train_epoch(self, epoch):
- If using hard class mining: re-mine hard classes at the start of each epoch
- For each batch from the sampler:
  1. Forward both model_pt (no_grad) and model_ft on the same batch
  2. Compute task_loss = cross_entropy(logits_ft, labels)
  3. Compute reg_loss based on method:
     - 'proxy_fda': ProxyFDALoss(features_pt, features_ft)
     - 'fda': FDALoss only (no proxies)
     - 'ldifs': LDIFS loss on feature pairs
     - 'l2sp': L2SP on weights
     - 'naive': no regularization
     - 'lpft': no regularization (different init)
  4. total_loss = task_loss + lambda * reg_loss
  5. Backward + optimizer step

evaluate(self, eval_datasets):
- Compute ALP on fine-tuning dataset test set
- Compute delta_LP on each eval dataset (using cached pre-trained ALP)
- Log everything

train(self):
- Main training loop: for each epoch, call train_epoch and optionally evaluate
- Save checkpoints at intervals

scripts/train_endtoend.py:
- CLI entry point: parse config + CLI overrides
- Instantiate trainer and run
- Usage: python scripts/train_endtoend.py --config configs/endtoend/eurosat.yaml --method proxy_fda

This is complex. Take your time and make sure the training loop is correct. Pay special attention to:
- The frozen model NEVER gets gradients
- The proxy generator is trained jointly (its params are in the optimizer)
- tau and b from FDA loss are also in the optimizer
- Hard class mining uses both models but with no_grad
- ALL code must be device-agnostic: accept --device flag, default to auto-detect CUDA. Never hardcode 'cuda'. Use tensor.device for creating new tensors.
- The script must work correctly on CPU (just slower) so I can smoke-test on my MacBook if needed
```

---

## PROMPT 17: Few-Shot Prompt Tuning Trainer
**Model: Opus**

```
Read docs/phase6-training.md and docs/phase7-prompts.md. Implement trainers/fewshot_trainer.py and scripts/train_fewshot.py:

This is similar to the end-to-end trainer but with prompt tuning instead of full fine-tuning.

Key differences:
1. The CLIP image encoder stays FROZEN. Only prompts are trained.
2. Need to implement or integrate prompt learners from models/prompt_learners.py
3. Two evaluation settings: base-to-new and cross-dataset

For prompt learners, implement at minimum CoOp (simplest, most important baseline):

CoOp (Zhou et al., 2022a):
- Learn M continuous prompt tokens that are prepended to the class name embedding
- The text encoder processes [learned_prompt] + [class_name] → text features
- Image features from frozen CLIP image encoder
- Logits = cosine_similarity(image_features, text_features) * temperature
- Only the M prompt tokens are trained
- Default: M=16 tokens, lr=2e-3, 200 epochs

The trainer should:
1. Support different prompt methods via config (start with CoOp)
2. Apply Proxy-FDA regularization to the image features:
   - features_pt = frozen_clip.encode_image(x)  [these don't change since encoder is frozen]
   - features_ft = prompted_clip.encode_image(x) [for VPT these change; for CoOp image features don't change]
   
   IMPORTANT: For CoOp specifically, the image encoder is frozen so image features DON'T change. 
   The regularization should be on the JOINT image-text representation or on the logit level.
   Actually, re-reading the paper: for CoOp, Proxy-FDA is applied on the features that go into classification.
   Since CoOp modifies text features but not image features, FDA regularizes the text-side features.
   For VPT, image features DO change, so FDA is on image features.
   For MaPLe, both change.
   Handle this based on what the prompt method modifies.

3. Evaluation for base-to-new:
   - ABase: accuracy on base class test split
   - ANew: accuracy on new class test split  
   - delta_New: ANew(prompted) - ANew(pretrained)
   - AH: harmonic mean of ABase and ANew = 2 * ABase * ANew / (ABase + ANew)

4. Run 3 seeds and average results

scripts/train_fewshot.py:
- Usage: python scripts/train_fewshot.py --config configs/fewshot/base_to_new.yaml --prompt_method coop --regularization proxy_fda --shots 16 --seed 1
```

---

## PROMPT 18: Continual Fine-Tuning Trainer
**Model: Sonnet**

```
Read docs/phase6-training.md, the continual trainer section. Implement trainers/continual_trainer.py and scripts/train_continual.py:

This wraps the EndToEndTrainer to run sequentially on multiple tasks.

Algorithm:
1. Start with pre-trained model (keep a frozen copy that NEVER changes across tasks)
2. For each task in sequence [task1, task2, task3]:
   a. Fine-tune current model on task_i using EndToEndTrainer (with Proxy-FDA)
   b. The pre-trained reference for FDA is ALWAYS the original pre-trained model (not the model after previous task)
   c. After fine-tuning on task_i, evaluate:
      - ALP on task_i test set
      - ALP on ALL previous tasks' test sets (check for catastrophic forgetting)
      - delta_LP on 6 other datasets not in the sequence
3. Report final results

Task sequences from paper:
- SVHN → CIFAR10 → RESISC45
- SVHN → CIFAR100 → RESISC45
- SVHN → Cars → RESISC45

scripts/train_continual.py:
- Usage: python scripts/train_continual.py --config configs/continual/three_task.yaml --method proxy_fda --sequence 0
  (sequence 0/1/2 for the three sequences)
```

---

## PROMPT 19: Evaluation Script
**Model: Sonnet**

```
Implement scripts/evaluate.py — a standalone evaluation script that can:

1. Load a checkpoint (or use a pre-trained model)
2. Compute ALP on specified datasets
3. Compute delta_LP between a fine-tuned checkpoint and pre-trained model
4. Compute L2 feature distance and OTDD (optional, expensive)
5. Generate a results table (printed + saved as CSV)

Usage examples:
  # Evaluate a fine-tuned checkpoint on all datasets
  python scripts/evaluate.py --checkpoint checkpoints/eurosat_proxy_fda.pt --eval_datasets all
  
  # Compute pre-trained baselines and cache them
  python scripts/evaluate.py --model pretrained --arch ViT-B/32 --eval_datasets all --cache_alp
  
  # Compare two checkpoints
  python scripts/evaluate.py --checkpoint1 ckpt_fda.pt --checkpoint2 ckpt_proxy_fda.pt --eval_datasets all

Also implement scripts/compute_otdd.py for computing OTDD between pre-trained and fine-tuned feature distributions on a given dataset. This is separated because it's very expensive.
```

---

## PROMPT 20: Additional Prompt Learners (if targeting Table 2)
**Model: Opus**

```
Read docs/phase7-prompts.md. Extend models/prompt_learners.py with the remaining prompt tuning methods. We already have CoOp from Prompt 17. Now add:

1. CoCoOp (Zhou et al., 2022b):
   - Instance-conditioned prompts: a small network generates prompt tokens conditioned on image features
   - Prompt length 4, lr 2e-3, 10 epochs
   
2. VPT (Jia et al., 2022):
   - Visual Prompt Tuning: learnable tokens prepended to vision transformer input at each layer
   - The IMAGE encoder features change (unlike CoOp)
   - Prompt length 10, lr 2.5e-2, 50 epochs

3. MaPLe (Khattak et al., 2023a):
   - Multi-modal prompts in both text and vision branches
   - Prompt length 2, depth 9, lr 3.5e-3, 20 epochs

4. PromptSRC (Khattak et al., 2023b):
   - Combines temporal model ensembling with feature and logit regularization
   - Proxy-FDA should REPLACE PromptSRC's feature regularization but KEEP its logit regularization and ensembling
   - Prompt length 4, lr 2.5e-3, 50 epochs

For each, implement the core prompt learning module. Follow the original papers' code when available (most have public repos). The key thing is that each must expose:
- get_trainable_params() → list of parameters to optimize
- forward(images) → logits (handling both image and text paths internally)
- get_features(images) → features before the classification layer (for FDA)
```

---

## PROMPT 21: Run Script and Final Integration
**Model: Sonnet**

```
Create a master run script scripts/run_experiments.py that can reproduce all main paper results:

1. Reproduce Table 1 (end-to-end):
   python scripts/run_experiments.py --experiment table1 --gpu_ids 0,1,2,3

2. Reproduce Table 2 (few-shot base-to-new):
   python scripts/run_experiments.py --experiment table2 --gpu_ids 0,1,2,3

3. Reproduce Table 3 (continual):
   python scripts/run_experiments.py --experiment table3 --gpu_ids 0

4. Reproduce Figure 3 (training dynamics):
   python scripts/run_experiments.py --experiment figure3 --gpu_ids 0

The script should:
- Launch multiple training runs in parallel across GPUs
- Track which experiments have completed (resume-friendly)
- Collect all results into a single results/ directory
- Generate summary tables matching the paper's format (LaTeX-ready)
- Estimate remaining time based on completed runs

Also create a README.md with:
- Project description
- Setup instructions (conda env, data download)
- How to run each experiment
- Expected results vs. paper's reported numbers
```

---

## Quick Reference: Model Selection per Prompt

| # | Prompt | Model | Why |
|---|--------|-------|-----|
| 0 | Conda env | Sonnet | Boilerplate |
| 1 | Project skeleton | Sonnet | File creation |
| 2 | Transforms | Sonnet | Simple utils |
| 3 | Dataset registry | Sonnet | Data loading boilerplate |
| 4 | Batch sampler | Sonnet | Simple sampling logic |
| 5 | CLIP wrapper + heads | **Opus** | Tricky model architecture |
| 6 | kNN utility | Sonnet | Simple tensor ops |
| 7 | FDA loss | **Opus** | Core math, easy to get wrong |
| 8 | Proxy generator | **Opus** | Complex architecture |
| 9 | Proxy learning loss | **Opus** | Tricky loss function |
| 10 | Integrated Proxy-FDA | **Opus** | Full integration, most complex |
| 11 | Hard class mining | Sonnet | Greedy algorithm |
| 12 | Baselines | Sonnet | Simple losses |
| 13 | Metrics | Sonnet | Straightforward |
| 14 | Logging + checkpoints | Sonnet | Utility code |
| 15 | Configs | Sonnet | YAML files |
| 16 | End-to-end trainer | **Opus** | Complex training loop |
| 17 | Few-shot trainer | **Opus** | Complex, prompt integration |
| 18 | Continual trainer | Sonnet | Wraps existing trainer |
| 19 | Evaluation script | Sonnet | Orchestration |
| 20 | Extra prompt learners | **Opus** | Complex architectures |
| 21 | Run script + README | Sonnet | Orchestration |

**Opus count: 8 prompts** (5, 7, 8, 9, 10, 16, 17, 20)
**Sonnet count: 14 prompts** (0-4, 6, 11-15, 18, 19, 21)
