# Phase 3: kNN Utility & FDA Loss

## utils/knn.py

```python
def compute_knn_graph(features: Tensor, K: int) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute kNN graph from pre-trained features within a batch.
    
    Args:
        features: [B, d] PRE-TRAINED feature batch (L2-normalized or raw — we compute cosine sim)
        K: neighborhood size (must be > n where n=samples_per_class)
    
    Returns:
        neighbor_indices: [B, K] — indices of K nearest neighbors per sample (excluding self)
        sim_positive: [B, K] — cosine similarities to the K neighbors
        sim_negative: [B, B-K-1] — cosine similarities to all non-neighbors (excluding self)
    
    Implementation:
    1. L2-normalize features: features = F.normalize(features, dim=1)
    2. Compute cosine similarity matrix: S = features @ features.T  → [B, B]
    3. Zero out diagonal (exclude self): S.fill_diagonal_(-inf) before topk
    4. Top-K per row → neighbor_indices, sim_positive
    5. Remaining indices → sim_negative (preserve ordering)
    """
```

```python
def partition_batch(features_finetuned: Tensor, neighbor_indices: Tensor) -> Tuple[Tensor, Tensor]:
    """Partition fine-tuned features into positive (neighbor) and negative (non-neighbor) sets.
    
    Args:
        features_finetuned: [B, d]
        neighbor_indices: [B, K] from compute_knn_graph on pre-trained features
    
    Returns:
        X_pos: [B, K, d] — neighbor features for each sample
        X_neg: [B, B-K-1, d] — non-neighbor features for each sample
    
    Must be fully batched — no Python for-loops over B.
    Use advanced indexing: X_pos[i] = features_finetuned[neighbor_indices[i]]
    """
```

## losses/fda_loss.py

**Equation 2 from the paper — the Sigmoid loss for Feature Distribution Alignment:**

```
L_FDA^i = (1/(|X|-1)) * Σ_{j≠i} log(1 + exp(w_ij * (-cos(x_i, x_j)/τ + b)))
```

```python
class FDALoss(nn.Module):
    """Feature Distribution Alignment loss.
    
    Parameters:
        tau: nn.Parameter, initialized to log(10) ≈ 2.3026. LEARNABLE temperature.
        b: nn.Parameter, initialized to -10.0. LEARNABLE bias.
    
    Forward(features_ft, neighbor_indices, sim_pos, sim_neg):
        features_ft: [B, d] — fine-tuned features (require grad)
        neighbor_indices: [B, K] — from kNN on pre-trained features
        sim_pos: [B, K] — pre-trained cosine sims to neighbors (ŵ_i^+)
        sim_neg: [B, B-K-1] — pre-trained cosine sims to non-neighbors (ŵ_i^-)
        
        Returns: scalar loss (batch mean)
    
    Implementation:
    1. Compute pairwise cosine similarity of fine-tuned features: 
       cos_sim = F.normalize(features_ft) @ F.normalize(features_ft).T  → [B, B]
    
    2. For each sample i, construct the weight vector w_i [B-1]:
       - w_ij = +ŵ_ij  if j ∈ neighbors (sim_pos values)
       - w_ij = -ŵ_ij  if j ∉ neighbors (NEGATED sim_neg values)
       
       SIGN CONVENTION IS CRITICAL:
       - Positive w_ij for neighbors → loss pushes cos(x_i,x_j) HIGH (pull together)
       - Negative w_ij for non-neighbors → loss pushes cos(x_i,x_j) LOW (push apart)
    
    3. Compute per-pair loss: log(1 + exp(w_ij * (-cos_ft(x_i,x_j)/τ + b)))
       - For neighbor j: w_ij > 0, so loss is low when cos is high (good alignment)
       - For non-neighbor j: w_ij < 0, so loss is low when cos is low (good separation)
    
    4. Average over all j≠i, then average over batch.
    
    Key detail: τ and b are SHARED across all samples and all pairs.
    They are optimized jointly with the model via the same optimizer.
    """
```

**Vectorized implementation sketch:**
```python
def forward(self, features_ft, neighbor_indices, sim_pos, sim_neg):
    B = features_ft.shape[0]
    
    # Cosine similarity matrix of fine-tuned features
    feat_norm = F.normalize(features_ft, dim=1)
    cos_matrix = feat_norm @ feat_norm.T  # [B, B]
    
    # Build weight matrix W [B, B] where W[i,j] = w_ij
    # Initialize with negative similarities (non-neighbor assumption)
    # Then overwrite neighbor positions with positive similarities
    W = torch.zeros(B, B, device=features_ft.device)
    # ... (scatter sim_pos into neighbor positions, -sim_neg into others)
    
    # Compute loss matrix: log(1 + exp(W * (-cos_matrix/τ + b)))
    logits = W * (-cos_matrix / self.tau + self.b)
    loss_matrix = torch.log1p(torch.exp(logits))  # use log1p for stability
    
    # Mask diagonal (exclude self)
    mask = ~torch.eye(B, dtype=torch.bool, device=features_ft.device)
    loss = loss_matrix[mask].view(B, B-1).mean(dim=1).mean()
    
    return loss
```

## Verification (laptop-safe 🖥️)

```python
import torch
from utils.knn import compute_knn_graph, partition_batch
from losses.fda_loss import FDALoss

# kNN test
feats = torch.randn(64, 512)
K = 8
idx, sp, sn = compute_knn_graph(feats, K)
assert idx.shape == (64, 8)
assert sp.shape == (64, 8)
assert sn.shape == (64, 55)
for i in range(64):
    assert i not in idx[i], f"Self-loop at {i}"
assert sp.min() >= -1 and sp.max() <= 1

# Partition test
X_pos, X_neg = partition_batch(feats, idx)
assert X_pos.shape == (64, 8, 512)
assert X_neg.shape == (64, 55, 512)

# FDA loss test
fda = FDALoss()
x_ft = torch.randn(64, 512, requires_grad=True)
loss = fda(x_ft, idx, sp, sn)
loss.backward()
assert loss.dim() == 0
assert x_ft.grad is not None
assert fda.tau.grad is not None
assert fda.b.grad is not None

# Sign convention test: create aligned features → should get lower loss
# Make fine-tuned features identical to pre-trained (perfect alignment)
x_aligned = feats.clone().requires_grad_(True)
loss_aligned = fda(x_aligned, idx, sp, sn)
# Random features → higher loss
x_random = torch.randn(64, 512, requires_grad=True)
loss_random = fda(x_random, idx, sp, sn)
print(f"Aligned loss: {loss_aligned.item():.4f}, Random loss: {loss_random.item():.4f}")
# Aligned should generally be lower (not guaranteed with random init of tau/b, but directionally correct)
```
