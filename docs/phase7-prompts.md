# Phase 7: Prompt Learners (for Table 2 reproduction)

**Lower priority — only needed to reproduce Table 2. Table 1 works without this.**

## models/prompt_learners.py

All prompt learners share this interface:
```python
class PromptLearner(nn.Module):
    def get_trainable_params(self) -> List[nn.Parameter]: ...
    def forward(self, images) -> Tensor:  # returns logits [B, C]
    def get_features(self, images) -> Tensor:  # returns features [B, d] for FDA
```

### CoOp (Zhou et al., 2022a) — implement first, simplest

- Learn M=16 continuous prompt tokens, prepended to class name embeddings
- Text encoder processes: [v1, v2, ..., vM, class_name_tokens] → text features
- Logits = cosine_sim(image_features, text_features) × exp(log_temperature)
- Image encoder is FROZEN; only prompt tokens are trained
- **For FDA:** image features don't change (frozen encoder), so regularize on the text-side features or the joint similarity space

Config: M=16, lr=2e-3, 200 epochs, SGD

### CoCoOp (Zhou et al., 2022b)

- Instance-conditioned: small network (Linear→ReLU→Linear) maps image features to a bias vector
- Prompt = learned_base_prompt + instance_bias
- Config: M=4, lr=2e-3, 10 epochs

### VPT (Jia et al., 2022)

- Learnable tokens prepended to ViT input at each transformer layer
- Image features DO change → FDA applies directly on image features
- Config: 10 prompt tokens, lr=2.5e-2, 50 epochs

### MaPLe (Khattak et al., 2023a)

- Prompts in both text AND vision branches with coupling
- Both image and text features change
- Config: M=2, depth=9, lr=3.5e-3, 20 epochs

### PromptSRC (Khattak et al., 2023b)

- Adds feature-level and logit-level regularization + temporal model ensembling
- **Proxy-FDA integration:** REPLACE PromptSRC's feature regularization with Proxy-FDA, KEEP its logit regularization and ensembling
- Config: M=4, lr=2.5e-3, 50 epochs

### CLIPood (Shu et al., 2023)

- Maintains weighted ensemble of pre-trained and fine-tuned models (temporal ensembling)
- **Proxy-FDA integration:** ADD Proxy-FDA on top of CLIPood's existing method

## Few-Shot Evaluation Protocol

**Base-to-New (Table 2):**
1. Split classes 50/50: base (first half alphabetical) / new (second half)
2. Sample K=16 shots per base class for training
3. Evaluate:
   - ABase: accuracy on base class test split
   - ANew: accuracy on new class test split (never seen during training)
   - ΔNew = ANew(prompted) - ANew(pretrained CLIP)
   - AH = 2 × ABase × ANew / (ABase + ANew)
4. Average over 3 random seeds

**Cross-Dataset (Table 7):**
1. Prompt tune on ImageNet (K=16 shots)
2. Evaluate accuracy A and change ΔA on 10 other datasets

## Reference Implementations

Most methods have public repos — use as reference:
- CoOp/CoCoOp: https://github.com/KaiyangZhou/CoOp
- MaPLe: https://github.com/muzairkhattak/multimodal-prompt-learning
- PromptSRC: https://github.com/muzairkhattak/PromptSRC
- VPT: https://github.com/KMnP/vpt
