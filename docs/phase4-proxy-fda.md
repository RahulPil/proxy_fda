# Phase 4: Proxy Generator, Proxy Learning Loss, Integrated Proxy-FDA

## losses/proxy_generator.py

**Architecture from Figure 6 (~23.6k parameters total):**

```python
class ProxyGenerator(nn.Module):
    """Generates synthetic features (proxies) to augment FDA.
    
    Args:
        feature_dim (int): d, feature dimensionality (e.g., 512)
        K (int): neighborhood size (number of positive neighbors)
        batch_size (int): B (total batch size)
        s (float): proxy ratio, default 0.4
            n_p_pos = max(1, int(s * K))
            n_p_neg = max(1, int(s * (B - K - 1)))
    """
```

**Architecture details:**

1. **Attention layer with mask:**
   - Input: concatenate X_pos `[batch, d, K]` and X_neg `[batch, d, B-K-1]` → `[batch, d, B-1]`
   - Transpose to `[batch, B-1, d]` for standard attention
   - Single-head or multi-head self-attention
   - **Attention mask**: block matrix that prevents cross-set attention
     ```
     mask[i,j] = True (allow) if both i,j < K (both positive)
     mask[i,j] = True (allow) if both i,j >= K (both negative)  
     mask[i,j] = False (block) otherwise
     ```
   - Output: X_dot `[batch, B-1, d]` → split back into X_dot_pos `[batch, K, d]` and X_dot_neg `[batch, B-K-1, d]`

2. **Positive proxy branch (h_plus):**
   - Two 1D conv layers on X_dot_pos (transposed to `[batch, d, K]`)
   - Conv1d(d, d, kernel_size=1) → ReLU → Conv1d(d, n_p_pos, kernel_size=1)
   - Output: pooling weights S_pos `[batch, K, n_p_pos]` (after softmax over K dim)
   - **Pooling:**
     - P_pos = X_dot_pos.transpose × S_pos → `[batch, d, n_p_pos]` (convex combinations)
     - sim_est_pos = S_pos.T × sim_pos → `[batch, n_p_pos]` (pooled similarity estimates)

3. **Negative proxy branch (h_minus):** same architecture as h_plus but with n_p_neg output channels

**Critical: softmax normalization of pooling weights ensures convex combinations.**

## losses/proxy_learning_loss.py

**Equations 3-4: Loss for training the proxy generator online.**

```python
class ProxyLearningLoss(nn.Module):
    """Trains proxy generator to produce valid, diverse proxies.
    
    Args:
        alpha (float): weight for variance loss, default 5.0
        epsilon (float): numerical stability, default 1e-8
    
    Note: tau and b should be SHARED with FDALoss (pass as arguments or share module).
    """
```

**L_proxy = L_{P_pos} + L_{P_neg}**

For L_{P_pos} (Eq. 3):
```
(1/n_p_pos) * Σ_j (1/|X|) * Σ_{x_l ∈ X} log(1 + exp(w_l * (-cos(p_j^+, x_l)/τ + b)))
+ α * L_var(P_pos)
```
- `w_l = +1` if `x_l ∈ X_pos` (neighbor), `w_l = -1` if `x_l ∈ X_neg` (non-neighbor)
- Constrains positive proxies to lie in the positive feature manifold

For L_{P_neg} (Eq. 4): same but with **flipped** w_l:
- `w_l = -1` if `x_l ∈ X_pos`, `w_l = +1` if `x_l ∈ X_neg`
- Constrains negative proxies to lie in the negative feature manifold

**Variance loss (diversity):**
```
L_var(P) = (1/d) * Σ_{j=1}^{d} max(0, 1 - sqrt(Var(P[j, :]) + ε))
```
- P has shape `[d, n_proxies]`
- Compute variance along the proxy dimension for each feature dimension
- Penalizes low variance → encourages diverse proxies
- α = 5.0 (fixed for all experiments)

## losses/proxy_fda_loss.py

**Equation 5: The full integrated loss.**

```python
class ProxyFDALoss(nn.Module):
    """Complete Proxy-FDA: FDA + proxy generation + proxy learning.
    
    Submodules owned:
    - self.fda_loss: FDALoss (has learnable tau, b)
    - self.proxy_generator: ProxyGenerator
    - self.proxy_learning_loss: ProxyLearningLoss (shares tau, b with fda_loss)
    
    Args:
        feature_dim, K, batch_size, s, alpha
        fda_only (bool): if True, skip proxy generation (ablation mode)
    """
    
    def forward(self, x_pretrained, x_finetuned):
        """
        Args:
            x_pretrained: [B, d] from frozen model (detached, no grad)
            x_finetuned: [B, d] from trainable model (requires grad)
        
        Returns:
            total_loss: scalar
            metrics: dict with 'fda_loss', 'proxy_loss', 'total_loss' values
        
        Steps:
        1. compute_knn_graph(x_pretrained, K) → indices, sim_pos, sim_neg
        2. partition_batch(x_finetuned, indices) → X_pos_ft, X_neg_ft
        3. If not fda_only:
           a. proxy_generator(X_pos_ft, X_neg_ft, sim_pos, sim_neg) → P_pos, P_neg, sim_est_pos, sim_est_neg
           b. Concatenate: aug_pos = cat([X_pos_ft, P_pos]), aug_neg = cat([X_neg_ft, P_neg])
           c. Concatenate sims: aug_sim_pos = cat([sim_pos, sim_est_pos]), aug_sim_neg = cat([sim_neg, sim_est_neg])
           d. Update K_aug = K + n_p_pos for the augmented FDA
           e. proxy_learning_loss(P_pos, P_neg, x_finetuned, neighbor_mask) → proxy_loss
        4. fda_loss(x_finetuned_or_augmented, indices_or_aug, sims...) → fda_loss_val
        5. total = fda_loss_val + proxy_loss (if applicable)
        """
```

**Important integration detail:** When computing FDA on augmented features, the neighbor indices change because the "batch" is now larger (real + proxy features). You need to adjust the indexing. Alternatively, implement it so that for each sample i, you directly pass its augmented positive set `[X_pos_i, P_pos_i]` and negative set `[X_neg_i, P_neg_i]` with their concatenated similarities into the per-sample FDA computation.

## Verification (all laptop-safe 🖥️)

```python
import torch
from losses.proxy_generator import ProxyGenerator
from losses.proxy_learning_loss import ProxyLearningLoss
from losses.proxy_fda_loss import ProxyFDALoss

# Proxy generator
d, K, B, s = 512, 8, 64, 0.4
gen = ProxyGenerator(d, K, B, s)
n_params = sum(p.numel() for p in gen.parameters())
print(f"Params: {n_params}")  # ~23.6k
assert 15000 < n_params < 35000

X_pos = torch.randn(4, d, K)
X_neg = torch.randn(4, d, B-K-1)
sim_pos = torch.randn(4, K)
sim_neg = torch.randn(4, B-K-1)
P_pos, P_neg, sp, sn = gen(X_pos, X_neg, sim_pos, sim_neg)
n_pp = max(1, int(s*K))
n_pn = max(1, int(s*(B-K-1)))
assert P_pos.shape == (4, d, n_pp)
assert P_neg.shape == (4, d, n_pn)

# Gradients flow
(P_pos.sum() + P_neg.sum()).backward()
for name, p in gen.named_parameters():
    assert p.grad is not None, f"No grad: {name}"

# Full Proxy-FDA
loss_fn = ProxyFDALoss(feature_dim=512, K=8, batch_size=64)
x_pt = torch.randn(64, 512)
x_ft = torch.randn(64, 512, requires_grad=True)
loss, metrics = loss_fn(x_pt, x_ft)
loss.backward()
assert loss.dim() == 0
assert x_ft.grad is not None
assert not torch.isnan(loss)
print(f"Total: {metrics['total_loss']:.4f}, FDA: {metrics['fda_loss']:.4f}, Proxy: {metrics.get('proxy_loss', 0):.4f}")

# FDA-only mode
loss_fn_fda = ProxyFDALoss(feature_dim=512, K=8, batch_size=64, fda_only=True)
x_ft2 = torch.randn(64, 512, requires_grad=True)
loss2, _ = loss_fn_fda(x_pt, x_ft2)
loss2.backward()
print(f"FDA-only loss: {loss2.item():.4f}")
```
