# Phase 5: Hard Class Mining & Baseline Methods

## utils/hard_class_mining.py

**Algorithm from Appendix A:**

```python
class HardClassMiner:
    """Greedily selects m classes with highest inter-class FDA loss.
    
    Args:
        model_pretrained: frozen pre-trained model
        model_finetuned: current fine-tuned model
        dataset: training dataset
        m (int): number of classes to select (default 16)
        n (int): samples per class (default 4)
        C (int): candidate pool size (default 128)
        device: 'cpu' or 'cuda'
    
    Call frequency: once per epoch (not per step — too expensive).
    All forward passes use torch.no_grad().
    """
    
    def mine(self) -> List[int]:
        """
        1. Randomly sample C classes from dataset; sample n examples per class
        2. Extract features with BOTH models (no_grad)
        3. Pick random seed class from C candidates
        4. Greedy loop (m-1 iterations):
           - For each remaining candidate class c:
             - Compute sum of FDA loss (Eq. 2, K=n) between c's samples 
               and all already-selected classes' samples
           - Add the class with LARGEST FDA loss sum
        5. Return list of m selected class indices
        """
```

Also provide `RandomClassMiner` as a simple fallback.

**Implementation notes:**
- FDA loss computation in step 4 uses the same FDALoss module but with K=n
- Features from both models are needed: pre-trained for kNN graph, fine-tuned for loss
- The greedy selection is O(m * C * n²) per epoch — manageable

## losses/baselines.py

Three baseline regularization methods, all with the same interface:

```python
class L2SP(nn.Module):
    """Weight-space regularization (Li et al., 2018).
    L = λ * Σ ||θ - θ̂||² over all model parameters.
    """
    def forward(self, model_ft, model_pt) -> Tensor:
        loss = 0
        for p_ft, p_pt in zip(model_ft.parameters(), model_pt.parameters()):
            loss += (p_ft - p_pt.detach()).pow(2).sum()
        return loss

class LDIFS(nn.Module):
    """Point-wise feature-space regularization (Mukhoti et al., 2024).
    L = λ * (1/B) * Σ_i ||f_θ(x_i) - f_θ̂(x_i)||²
    """
    def forward(self, features_ft, features_pt) -> Tensor:
        return (features_ft - features_pt.detach()).pow(2).mean()

def wise_ft(model_pt, model_ft, alpha) -> nn.Module:
    """Weight-space ensembling (Wortsman et al., 2022b). Post-hoc, not a training loss.
    θ_final = α * θ_pt + (1 - α) * θ_ft
    Returns a new model with interpolated weights. alpha tuned on validation.
    """
```

## Verification (laptop-safe 🖥️)

```python
import torch, torch.nn as nn
from losses.baselines import L2SP, LDIFS, wise_ft

# Mock models
model_pt = nn.Linear(512, 10)
model_ft = nn.Linear(512, 10)
model_ft.load_state_dict(model_pt.state_dict())  # start identical
with torch.no_grad():
    model_ft.weight.add_(0.1 * torch.randn_like(model_ft.weight))  # perturb

# L2SP
l2sp = L2SP()
loss = l2sp(model_ft, model_pt)
assert loss.item() > 0
loss.backward()
assert model_ft.weight.grad is not None

# LDIFS
ldifs = LDIFS()
f_ft = torch.randn(32, 512, requires_grad=True)
f_pt = torch.randn(32, 512)
loss = ldifs(f_ft, f_pt)
loss.backward()
assert f_ft.grad is not None

# WiSE-FT
merged = wise_ft(model_pt, model_ft, alpha=0.5)
# Merged weights should be midpoint
for p_m, p_pt, p_ft in zip(merged.parameters(), model_pt.parameters(), model_ft.parameters()):
    expected = 0.5 * p_pt + 0.5 * p_ft
    assert torch.allclose(p_m, expected)

# Hard class mining (test logic with mocks)
from utils.hard_class_mining import greedy_class_selection
# Provide mock per-class features and verify output
```
