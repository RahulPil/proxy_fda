"""Prompt learning modules for few-shot experiments (Table 2).

Implemented:
  - CoOp     (Zhou et al., 2022a): learnable text prompt tokens
  - CoCoOp   (Zhou et al., 2022b): instance-conditioned text prompts
  - VPT      (Jia et al., 2022):   visual prompt tuning (learnable tokens in ViT)
  - MaPLe    (Khattak et al., 2023a): multi-modal prompt learning (text + vision)
  - PromptSRC(Khattak et al., 2023b): prompt + feature/logit regularization + ensembling

All prompt learners expose a common interface:
  - forward(images) → (features, logits)
      features:  the representation that changes with training (for FDA)
      logits:    [B, num_classes] classification logits
  - trainable_parameters() → generator of Parameters to optimize
  - features_change_with_input: bool — True if the features returned by
      forward() depend on the *input images* through learnable params.
      False for CoOp/CoCoOp (text features); True for VPT/MaPLe/PromptSRC.
  - get_image_features(images) → [B, d] features for FDA when
      features_change_with_input is True.
  - _encode_image(images) → [B, d] frozen image features (no learnable prompt).
"""

from typing import Generator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ═══════════════════════════════════════════════════════════════════════════
# CoOp  (Context Optimization — Zhou et al., 2022a)
# ═══════════════════════════════════════════════════════════════════════════

class CoOp(nn.Module):
    """Learnable text-side prompt for CLIP zero-shot classification.

    Architecture:
      M learnable vectors [v1, …, vM] are prepended to each class name's
      token embedding.  The full text sequence for class c is:

          [SOS_emb, v1, …, vM, name_tok_emb_1, …, name_tok_emb_L, EOS_emb, PAD…]

      which is fed through the frozen CLIP text transformer + projection.

    Image features come from the frozen CLIP visual encoder and are NOT
    modified.  Logits = cosine_sim(img_feats, text_feats) × exp(log_scale).

    For Proxy-FDA: since image features don't change, FDA regularization is
    applied on the **text features** (the representation that actually
    changes during training).  ``forward()`` returns text_features as the
    first output.

    Args:
        clip_model:   open_clip CLIP model (we extract sub-modules and freeze
                      them; the original object is not kept).
        tokenizer:    open_clip tokenizer callable.
        class_names:  list of class name strings.
        n_ctx:        number of learnable context tokens M (default 16).
    """

    # Whether the features returned by forward() depend on learnable params
    # that interact with the input images.  False for CoOp: text features
    # are independent of which image is passed in.
    features_change_with_input: bool = False

    def __init__(
        self,
        clip_model: nn.Module,
        tokenizer,
        class_names: List[str],
        n_ctx: int = 16,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.n_classes = len(class_names)

        # ── Extract frozen CLIP sub-modules ─────────────────────────────
        dtype = clip_model.token_embedding.weight.dtype
        d_model = clip_model.transformer.width

        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.text_transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.logit_scale = clip_model.logit_scale
        self.visual = clip_model.visual

        # Attention mask (causal mask for text transformer)
        attn_mask = getattr(clip_model, "attn_mask", None)
        if attn_mask is not None:
            self.register_buffer("attn_mask", attn_mask, persistent=False)
        else:
            self.attn_mask = None

        # Text pooling style
        self.text_pool_type = getattr(clip_model, "text_pool_type", "argmax")

        # Freeze everything we extracted
        for mod in (self.token_embedding, self.text_transformer,
                    self.ln_final, self.visual):
            for p in mod.parameters():
                p.requires_grad_(False)
        self.positional_embedding.requires_grad_(False)
        if isinstance(self.text_projection, nn.Parameter):
            self.text_projection.requires_grad_(False)
        elif isinstance(self.text_projection, nn.Module):
            for p in self.text_projection.parameters():
                p.requires_grad_(False)
        self.logit_scale.requires_grad_(False)

        # ── Learnable context vectors (the ONLY trained parameters) ─────
        ctx_vectors = torch.randn(n_ctx, d_model, dtype=dtype) * 0.02
        self.ctx = nn.Parameter(ctx_vectors)  # [M, d_model]

        # ── Pre-compute class-name token IDs and embeddings ─────────────
        # Tokenize bare class names: "a {name}." gives [SOS, a, name..., ., EOS, PAD]
        # We only need the name tokens; we strip "a " and build our own layout.
        prompts_tokenized = tokenizer(
            [f"{name}" for name in class_names]
        )  # [C, 77]  —  [SOS, name_tok_1, ..., name_tok_L, EOS, 0, 0, ...]
        self.register_buffer("_class_token_ids", prompts_tokenized)

        with torch.no_grad():
            class_embs = self.token_embedding(prompts_tokenized)  # [C, 77, d]
        self.register_buffer("_class_token_embs", class_embs)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute (features, logits) for a batch of images.

        Returns:
            text_features: [C, d] — prompted text class prototypes (these change
                           with training; use for FDA regularization).
            logits:        [B, C] — cosine similarity × temperature.
        """
        image_features = self._encode_image(images)          # [B, d]
        text_features = self._encode_prompted_text()         # [C, d]

        img_norm = F.normalize(image_features, dim=1)
        txt_norm = F.normalize(text_features, dim=1)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * (img_norm @ txt_norm.T)       # [B, C]

        return text_features, logits

    def get_image_features(self, images: Tensor) -> Tensor:
        """Return frozen image features [B, d]."""
        return self._encode_image(images)

    def trainable_parameters(self) -> Generator[nn.Parameter, None, None]:
        """Yield only the learnable context vectors."""
        yield self.ctx

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _encode_image(self, images: Tensor) -> Tensor:
        """Frozen visual encoder → [B, d]."""
        with torch.no_grad():
            feats = self.visual(images)
            if isinstance(feats, tuple):
                feats = feats[0]
            if feats.dim() > 2:
                feats = feats.flatten(1)
        return feats.detach()

    def _encode_prompted_text(self) -> Tensor:
        """Build prompted text embeddings and run the text encoder.

        Layout per class c (77 tokens total):
          [SOS_emb, v1, …, vM, name_tok_1, …, name_tok_L, EOS_emb, 0…]
                                |<--- from frozen embeddings --->|

        Returns: [C, d] text features.
        """
        device = self.ctx.device
        C = self.n_classes
        M = self.n_ctx

        # Frozen class embeddings on the right device
        class_embs = self._class_token_embs.to(device)   # [C, 77, d]
        class_ids  = self._class_token_ids.to(device)     # [C, 77]

        # SOS embedding: position 0 of each class's embedding (all the same)
        sos_emb = class_embs[:, 0:1, :]                   # [C, 1, d]

        # Learnable context (broadcast to all classes)
        ctx_expanded = self.ctx.unsqueeze(0).expand(C, -1, -1)  # [C, M, d]

        # Suffix: class-name tokens + EOS + PAD, starting at position 1
        # in the original tokenization.  We take [1, ..., 77-1-M] to fill
        # the remaining 77 - 1 - M slots after [SOS, ctx...].
        suffix_len = 77 - 1 - M
        suffix_emb = class_embs[:, 1:1 + suffix_len, :]   # [C, suffix_len, d]

        # Assemble: [SOS, ctx, suffix] → [C, 77, d]
        prompt_emb = torch.cat([sos_emb, ctx_expanded, suffix_emb], dim=1)

        # Build new token-ID tensor for EOS pooling.
        # Context positions get ID 0 (padding); suffix tokens keep originals.
        new_ids = torch.zeros(C, 77, dtype=torch.long, device=device)
        new_ids[:, 0] = class_ids[:, 0]                   # SOS
        new_ids[:, 1 + M:1 + M + suffix_len] = class_ids[:, 1:1 + suffix_len]

        # Add positional embeddings
        pos_emb = self.positional_embedding.to(device)     # [77, d]
        x = prompt_emb + pos_emb.unsqueeze(0)              # [C, 77, d]

        # Cast to transformer dtype
        cast_dtype = self.text_transformer.get_cast_dtype()
        if cast_dtype is not None:
            x = x.to(cast_dtype)

        # Text transformer
        attn = self.attn_mask.to(device) if self.attn_mask is not None else None
        x = self.text_transformer(x, attn_mask=attn)

        # Layer norm
        x = self.ln_final(x)                              # [C, 77, d_model]

        # Pool at EOS position
        if self.text_pool_type == "argmax":
            eos_idx = new_ids.argmax(dim=-1)               # [C]
            x = x[torch.arange(C, device=device), eos_idx]  # [C, d_model]
        else:
            x = x[:, 0, :]

        # Text projection
        if self.text_projection is not None:
            if isinstance(self.text_projection, nn.Linear):
                x = self.text_projection(x)
            else:
                x = x @ self.text_projection.to(device)

        return x  # [C, d]


# ═══════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═══════════════════════════════════════════════════════════════════════════

def _freeze_module(mod: nn.Module) -> None:
    """Freeze all parameters in *mod*."""
    for p in mod.parameters():
        p.requires_grad_(False)


def _freeze_param(p) -> None:
    """Freeze a parameter or all params in a module."""
    if isinstance(p, nn.Parameter):
        p.requires_grad_(False)
    elif isinstance(p, nn.Module):
        _freeze_module(p)


def _text_projection_forward(proj, x: Tensor, device) -> Tensor:
    """Apply text_projection whether it is nn.Linear or nn.Parameter."""
    if proj is None:
        return x
    if isinstance(proj, nn.Linear):
        return proj(x)
    return x @ proj.to(device)


def _build_prompted_text(
    ctx: Tensor,                # [M, d]
    class_embs: Tensor,         # [C, 77, d]
    class_ids: Tensor,          # [C, 77]
    n_ctx: int,
) -> Tuple[Tensor, Tensor]:
    """Assemble prompted text embeddings.

    Returns (prompt_emb [C, 77, d], new_ids [C, 77]) with context slots
    inserted after SOS.
    """
    C = class_embs.shape[0]
    M = n_ctx
    device = ctx.device

    sos_emb = class_embs[:, 0:1, :]                         # [C, 1, d]
    ctx_expanded = ctx.unsqueeze(0).expand(C, -1, -1)        # [C, M, d]
    suffix_len = 77 - 1 - M
    suffix_emb = class_embs[:, 1:1 + suffix_len, :]          # [C, suffix_len, d]
    prompt_emb = torch.cat([sos_emb, ctx_expanded, suffix_emb], dim=1)

    new_ids = torch.zeros(C, 77, dtype=torch.long, device=device)
    new_ids[:, 0] = class_ids[:, 0]
    new_ids[:, 1 + M:1 + M + suffix_len] = class_ids[:, 1:1 + suffix_len]

    return prompt_emb, new_ids


def _run_text_encoder(
    prompt_emb: Tensor,         # [N, 77, d]
    new_ids: Tensor,            # [N, 77]
    pos_emb: Tensor,            # [77, d]
    text_transformer: nn.Module,
    ln_final: nn.Module,
    text_projection,
    text_pool_type: str,
    attn_mask: Optional[Tensor],
) -> Tensor:
    """Run the text transformer on assembled prompt embeddings → [N, d_out]."""
    device = prompt_emb.device
    N = prompt_emb.shape[0]

    x = prompt_emb + pos_emb.unsqueeze(0)
    cast_dtype = text_transformer.get_cast_dtype()
    if cast_dtype is not None:
        x = x.to(cast_dtype)

    mask = attn_mask.to(device) if attn_mask is not None else None
    x = text_transformer(x, attn_mask=mask)
    x = ln_final(x)

    if text_pool_type == "argmax":
        eos_idx = new_ids.argmax(dim=-1)
        x = x[torch.arange(N, device=device), eos_idx]
    else:
        x = x[:, 0, :]

    x = _text_projection_forward(text_projection, x, device)
    return x


# ═══════════════════════════════════════════════════════════════════════════
# CoCoOp  (Conditional Context Optimization — Zhou et al., 2022b)
# ═══════════════════════════════════════════════════════════════════════════

class CoCoOp(nn.Module):
    """Instance-conditioned text prompts.

    Like CoOp, but the prompt tokens are *shifted* per image by a small
    meta-network:  ctx_i(x) = ctx_base_i + MetaNet(image_features).

    MetaNet: Linear(d_img, d_model // 16) → ReLU → Linear(d_model // 16, d_model)

    The image encoder is FROZEN.  Only the base context vectors and the
    meta-network are trained.  Text features now depend on the input image
    (instance-conditioned), but image features are still frozen.

    For FDA: ``features_change_with_input = True`` because the text features
    change per image.  Regularize the text features (same as CoOp, but now
    [B, C, d] instead of [C, d]).

    Args:
        clip_model:   open_clip CLIP model.
        tokenizer:    open_clip tokenizer.
        class_names:  list of class name strings.
        n_ctx:        number of learnable context tokens M (default 4).
    """

    features_change_with_input: bool = True

    def __init__(
        self,
        clip_model: nn.Module,
        tokenizer,
        class_names: List[str],
        n_ctx: int = 4,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.n_classes = len(class_names)

        # ── Extract frozen CLIP sub-modules ─────────────────────────────
        dtype = clip_model.token_embedding.weight.dtype
        d_model = clip_model.transformer.width
        self.d_model = d_model

        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.text_transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.logit_scale = clip_model.logit_scale
        self.visual = clip_model.visual

        attn_mask = getattr(clip_model, "attn_mask", None)
        if attn_mask is not None:
            self.register_buffer("attn_mask", attn_mask, persistent=False)
        else:
            self.attn_mask = None
        self.text_pool_type = getattr(clip_model, "text_pool_type", "argmax")

        # Freeze everything
        for mod in (self.token_embedding, self.text_transformer,
                    self.ln_final, self.visual):
            _freeze_module(mod)
        self.positional_embedding.requires_grad_(False)
        _freeze_param(self.text_projection)
        self.logit_scale.requires_grad_(False)

        # ── Learnable base context vectors ────────────────────────────
        self.ctx = nn.Parameter(torch.randn(n_ctx, d_model, dtype=dtype) * 0.02)

        # ── Meta-network: maps image features → per-token bias ────────
        # Image feature dim = visual output dim (after projection)
        vis_dim = clip_model.visual.output_dim
        meta_hidden = d_model // 16
        self.meta_net = nn.Sequential(
            nn.Linear(vis_dim, meta_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(meta_hidden, d_model),
        )

        # ── Pre-compute class token embeddings ────────────────────────
        prompts_tokenized = tokenizer([name for name in class_names])
        self.register_buffer("_class_token_ids", prompts_tokenized)
        with torch.no_grad():
            class_embs = self.token_embedding(prompts_tokenized)
        self.register_buffer("_class_token_embs", class_embs)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute (text_features, logits).

        Returns:
            text_features: [B*C, d] — instance-conditioned text features.
            logits:        [B, C].
        """
        B = images.shape[0]
        C = self.n_classes
        device = images.device

        # Frozen image features
        image_features = self._encode_image(images)  # [B, d_img]

        # Instance bias from meta-network
        bias = self.meta_net(image_features)          # [B, d_model]

        # Build per-image context: ctx_base + bias
        # ctx: [M, d_model], bias: [B, d_model] → [B, M, d_model]
        ctx_shifted = self.ctx.unsqueeze(0) + bias.unsqueeze(1)  # broadcast

        # Encode text for each image — batch over B*C prompts
        class_embs = self._class_token_embs.to(device)
        class_ids = self._class_token_ids.to(device)

        # Expand class embeddings for each image in the batch
        # class_embs: [C, 77, d] → [B, C, 77, d] → [B*C, 77, d]
        class_embs_exp = class_embs.unsqueeze(0).expand(B, -1, -1, -1)
        class_ids_exp = class_ids.unsqueeze(0).expand(B, -1, -1)

        # Build prompts: for each image, use its shifted context
        all_prompt_embs = []
        all_new_ids = []
        M = self.n_ctx
        for i in range(B):
            pe, ni = _build_prompted_text(
                ctx_shifted[i], class_embs_exp[i], class_ids_exp[i], M,
            )
            all_prompt_embs.append(pe)
            all_new_ids.append(ni)

        prompt_emb = torch.cat(all_prompt_embs, dim=0)  # [B*C, 77, d]
        new_ids = torch.cat(all_new_ids, dim=0)          # [B*C, 77]

        # Run text encoder on the B*C prompts
        text_features = _run_text_encoder(
            prompt_emb, new_ids,
            self.positional_embedding.to(device),
            self.text_transformer, self.ln_final,
            self.text_projection, self.text_pool_type, self.attn_mask,
        )  # [B*C, d]

        # Compute logits: each image i uses its own C text prototypes
        text_features_bc = text_features.view(B, C, -1)  # [B, C, d]
        img_norm = F.normalize(image_features, dim=1)     # [B, d]
        txt_norm = F.normalize(text_features_bc, dim=2)   # [B, C, d]
        logit_scale = self.logit_scale.exp()
        # Per-image dot product: [B, C]
        logits = logit_scale * (img_norm.unsqueeze(1) * txt_norm).sum(dim=2)

        return text_features, logits

    def get_image_features(self, images: Tensor) -> Tensor:
        """Return frozen image features [B, d]."""
        return self._encode_image(images)

    def trainable_parameters(self) -> Generator[nn.Parameter, None, None]:
        yield self.ctx
        for p in self.meta_net.parameters():
            yield p

    def _encode_image(self, images: Tensor) -> Tensor:
        with torch.no_grad():
            feats = self.visual(images)
            if isinstance(feats, tuple):
                feats = feats[0]
            if feats.dim() > 2:
                feats = feats.flatten(1)
        return feats.detach()


# ═══════════════════════════════════════════════════════════════════════════
# VPT  (Visual Prompt Tuning — Jia et al., 2022)
# ═══════════════════════════════════════════════════════════════════════════

class VPT(nn.Module):
    """Visual Prompt Tuning: learnable tokens in the vision transformer.

    Architecture (Deep VPT):
      At each ViT layer, P learnable prompt tokens are prepended to the
      sequence.  The image encoder's representations change, while the text
      encoder stays frozen.

      For layer l:
        x_l = TransformerBlock_l( [prompt_l ; cls_token ; patch_tokens] )
      Prompts are stripped after each layer so they don't accumulate.

    The text encoder uses standard zero-shot class-name prompts
    ("a photo of a {class}") through the frozen CLIP pipeline.

    For FDA: ``features_change_with_input = True`` — regularize image features.
    ``_encode_image`` returns *frozen* features (no prompts).
    ``get_image_features`` returns *prompted* features.

    Args:
        clip_model:   open_clip CLIP model.
        tokenizer:    open_clip tokenizer.
        class_names:  list of class name strings.
        n_prompt:     number of visual prompt tokens per layer (default 10).
        deep:         if True, use separate prompts per layer (default True).
    """

    features_change_with_input: bool = True

    def __init__(
        self,
        clip_model: nn.Module,
        tokenizer,
        class_names: List[str],
        n_prompt: int = 10,
        deep: bool = True,
    ):
        super().__init__()
        self.n_prompt = n_prompt
        self.n_classes = len(class_names)

        # ── Extract sub-modules ───────────────────────────────────────
        self.visual = clip_model.visual
        vis_width = self.visual.transformer.width
        n_layers = self.visual.transformer.layers

        # Freeze the entire visual encoder (we override its forward)
        _freeze_module(self.visual)

        # ── Text side (fully frozen) ──────────────────────────────────
        self.logit_scale = clip_model.logit_scale
        self.logit_scale.requires_grad_(False)

        # Compute frozen text features once and cache them
        text_features = self._compute_text_features(
            clip_model, tokenizer, class_names,
        )
        self.register_buffer("_text_features", text_features)  # [C, d]

        # ── Visual prompt tokens ──────────────────────────────────────
        self.deep = deep
        n_prompt_layers = n_layers if deep else 1
        # Each layer gets its own P prompt tokens of dimension vis_width
        self.prompt_tokens = nn.ParameterList([
            nn.Parameter(torch.randn(n_prompt, vis_width) * 0.02)
            for _ in range(n_prompt_layers)
        ])

    @staticmethod
    @torch.no_grad()
    def _compute_text_features(
        clip_model: nn.Module, tokenizer, class_names: List[str],
    ) -> Tensor:
        """Run frozen CLIP text encoder on "a photo of a {class}." prompts."""
        templates = [f"a photo of a {name}." for name in class_names]
        tokens = tokenizer(templates)
        device = next(clip_model.parameters()).device
        tokens = tokens.to(device)
        text_features = clip_model.encode_text(tokens)
        return text_features.detach()  # [C, d]

    # ------------------------------------------------------------------
    # Prompted visual forward
    # ------------------------------------------------------------------

    def _encode_image_prompted(self, images: Tensor) -> Tensor:
        """Run the ViT with learnable prompt tokens injected at each layer.

        Returns: [B, d_out] image features (with prompt influence).
        """
        vis = self.visual
        B = images.shape[0]
        device = images.device
        P = self.n_prompt

        # ── Patch embedding + CLS + positional ──────────────────────
        x = vis._embeds(images)  # [B, 1+N_patches, width]

        # ── Layer-by-layer with prompt injection ─────────────────────
        for layer_idx, block in enumerate(vis.transformer.resblocks):
            # Pick prompt tokens for this layer
            prompt_idx = layer_idx if self.deep else 0
            prompts = self.prompt_tokens[prompt_idx]       # [P, width]
            prompts_exp = prompts.unsqueeze(0).expand(B, -1, -1)  # [B, P, width]

            # Prepend prompts: [B, P + 1 + N_patches, width]
            x = torch.cat([prompts_exp, x], dim=1)

            # Run transformer block
            x = block(x)

            # Strip prompts (keep only CLS + patches)
            x = x[:, P:, :]

        # ── Pool + project (reuse visual's pool/proj) ─────────────────
        pooled, _ = vis._pool(x)
        if vis.proj is not None:
            pooled = pooled @ vis.proj
        return pooled

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns (image_features, logits).

        image_features: [B, d] — prompted image features (for FDA).
        logits:         [B, C] — cosine similarity × temperature.
        """
        image_features = self._encode_image_prompted(images)
        text_features = self._text_features.to(images.device)

        img_norm = F.normalize(image_features, dim=1)
        txt_norm = F.normalize(text_features, dim=1)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * (img_norm @ txt_norm.T)

        return image_features, logits

    def get_image_features(self, images: Tensor) -> Tensor:
        """Return prompted image features [B, d]."""
        return self._encode_image_prompted(images)

    def _encode_image(self, images: Tensor) -> Tensor:
        """Return FROZEN image features (no prompts) [B, d]."""
        with torch.no_grad():
            feats = self.visual(images)
            if isinstance(feats, tuple):
                feats = feats[0]
            if feats.dim() > 2:
                feats = feats.flatten(1)
        return feats.detach()

    def trainable_parameters(self) -> Generator[nn.Parameter, None, None]:
        for p in self.prompt_tokens:
            yield p


# ═══════════════════════════════════════════════════════════════════════════
# MaPLe  (Multi-modal Prompt Learning — Khattak et al., 2023a)
# ═══════════════════════════════════════════════════════════════════════════

class MaPLe(nn.Module):
    """Multi-modal Prompt Learning with coupled vision-language prompts.

    Architecture:
      - Learnable text context tokens (like CoOp), plus *coupled* vision
        prompt tokens at each ViT layer up to depth J.
      - A lightweight linear projection maps text prompt tokens at layer l
        to vision prompt tokens at the same layer, establishing cross-modal
        coupling.
      - Text prompts are injected into the text transformer at layers 0..J-1.
      - Vision prompts are derived from text prompts via the coupling projection
        and injected into the visual transformer at layers 0..J-1.
      - Both image and text features change with training.

    For FDA: ``features_change_with_input = True``.  Regularize image features.

    Args:
        clip_model:   open_clip CLIP model.
        tokenizer:    open_clip tokenizer.
        class_names:  list of class name strings.
        n_ctx:        prompt tokens per layer (default 2).
        depth:        number of layers with prompts (default 9).
    """

    features_change_with_input: bool = True

    def __init__(
        self,
        clip_model: nn.Module,
        tokenizer,
        class_names: List[str],
        n_ctx: int = 2,
        depth: int = 9,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.n_classes = len(class_names)
        self.depth = depth

        # ── Extract CLIP sub-modules ──────────────────────────────────
        dtype = clip_model.token_embedding.weight.dtype
        d_text = clip_model.transformer.width
        d_vis = clip_model.visual.transformer.width

        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.text_transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.logit_scale = clip_model.logit_scale
        self.visual = clip_model.visual

        attn_mask = getattr(clip_model, "attn_mask", None)
        if attn_mask is not None:
            self.register_buffer("attn_mask", attn_mask, persistent=False)
        else:
            self.attn_mask = None
        self.text_pool_type = getattr(clip_model, "text_pool_type", "argmax")

        # Freeze everything
        for mod in (self.token_embedding, self.text_transformer,
                    self.ln_final, self.visual):
            _freeze_module(mod)
        self.positional_embedding.requires_grad_(False)
        _freeze_param(self.text_projection)
        self.logit_scale.requires_grad_(False)

        # ── Text prompt tokens (per-layer) ────────────────────────────
        self.text_prompts = nn.ParameterList([
            nn.Parameter(torch.randn(n_ctx, d_text, dtype=dtype) * 0.02)
            for _ in range(depth)
        ])

        # ── Coupling projections: text_prompt → vision_prompt ─────────
        # One per layer (allows different mappings at different depths)
        self.coupling_projections = nn.ModuleList([
            nn.Linear(d_text, d_vis, bias=False)
            for _ in range(depth)
        ])

        # ── Tokenized class names ─────────────────────────────────────
        prompts_tokenized = tokenizer([name for name in class_names])
        self.register_buffer("_class_token_ids", prompts_tokenized)
        with torch.no_grad():
            class_embs = self.token_embedding(prompts_tokenized)
        self.register_buffer("_class_token_embs", class_embs)

    # ------------------------------------------------------------------
    # Multi-modal encoding
    # ------------------------------------------------------------------

    def _encode_prompted_text_deep(self) -> Tensor:
        """Run text transformer with deep prompt injection.

        At layer l < depth:
          - Replace first n_ctx tokens (after SOS) with text_prompts[l]
          - Run block l

        Returns: [C, d_out] text features.
        """
        device = self.text_prompts[0].device
        C = self.n_classes
        M = self.n_ctx

        class_embs = self._class_token_embs.to(device)
        class_ids = self._class_token_ids.to(device)

        # Initial prompt assembly (layer 0 text prompts)
        prompt_emb, new_ids = _build_prompted_text(
            self.text_prompts[0], class_embs, class_ids, M,
        )

        pos_emb = self.positional_embedding.to(device)
        x = prompt_emb + pos_emb.unsqueeze(0)

        cast_dtype = self.text_transformer.get_cast_dtype()
        if cast_dtype is not None:
            x = x.to(cast_dtype)

        attn = self.attn_mask.to(device) if self.attn_mask is not None else None

        # Layer-by-layer with prompt replacement at each deep layer
        for layer_idx, block in enumerate(self.text_transformer.resblocks):
            if layer_idx > 0 and layer_idx < self.depth:
                # Replace context token positions with the new layer's prompts
                ctx_l = self.text_prompts[layer_idx]
                if cast_dtype is not None:
                    ctx_l = ctx_l.to(cast_dtype)
                ctx_exp = ctx_l.unsqueeze(0).expand(C, -1, -1)
                x = torch.cat([x[:, 0:1, :], ctx_exp, x[:, 1 + M:, :]], dim=1)

            x = block(x, attn_mask=attn)

        x = self.ln_final(x)

        # Pool at EOS
        if self.text_pool_type == "argmax":
            eos_idx = new_ids.argmax(dim=-1)
            x = x[torch.arange(C, device=device), eos_idx]
        else:
            x = x[:, 0, :]

        x = _text_projection_forward(self.text_projection, x, device)
        return x

    def _encode_image_prompted(self, images: Tensor) -> Tensor:
        """Run ViT with vision prompts derived from text prompts via coupling.

        Returns: [B, d_out] image features.
        """
        vis = self.visual
        B = images.shape[0]
        P = self.n_ctx

        x = vis._embeds(images)  # [B, 1+N_patches, d_vis]

        for layer_idx, block in enumerate(vis.transformer.resblocks):
            if layer_idx < self.depth:
                # Derive vision prompts from text prompts via coupling
                text_ctx = self.text_prompts[layer_idx]  # [P, d_text]
                vis_ctx = self.coupling_projections[layer_idx](text_ctx)  # [P, d_vis]
                vis_ctx_exp = vis_ctx.unsqueeze(0).expand(B, -1, -1)

                # Prepend vision prompts
                x = torch.cat([vis_ctx_exp, x], dim=1)
                x = block(x)
                # Strip prompts
                x = x[:, P:, :]
            else:
                x = block(x)

        pooled, _ = vis._pool(x)
        if vis.proj is not None:
            pooled = pooled @ vis.proj
        return pooled

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns (image_features, logits).

        image_features: [B, d] prompted image features (for FDA).
        logits:         [B, C].
        """
        image_features = self._encode_image_prompted(images)
        text_features = self._encode_prompted_text_deep()

        img_norm = F.normalize(image_features, dim=1)
        txt_norm = F.normalize(text_features, dim=1)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * (img_norm @ txt_norm.T)

        return image_features, logits

    def get_image_features(self, images: Tensor) -> Tensor:
        return self._encode_image_prompted(images)

    def _encode_image(self, images: Tensor) -> Tensor:
        """Frozen image features (no prompts)."""
        with torch.no_grad():
            feats = self.visual(images)
            if isinstance(feats, tuple):
                feats = feats[0]
            if feats.dim() > 2:
                feats = feats.flatten(1)
        return feats.detach()

    def trainable_parameters(self) -> Generator[nn.Parameter, None, None]:
        for p in self.text_prompts:
            yield p
        for m in self.coupling_projections:
            for p in m.parameters():
                yield p


# ═══════════════════════════════════════════════════════════════════════════
# PromptSRC  (Prompt Learning with Self-Regulating Constraints —
#             Khattak et al., 2023b)
# ═══════════════════════════════════════════════════════════════════════════

class PromptSRC(nn.Module):
    """PromptSRC: deep text prompts + feature/logit regularization + ensembling.

    Architecture:
      - Deep text prompts at each text transformer layer (like MaPLe's text
        side but without coupling to vision).
      - Two self-regulating losses:
          1. *Feature regularization*: L2 between prompted and zero-shot text
             features.  **Replaced by Proxy-FDA** when regularization='proxy_fda'.
          2. *Logit regularization*: KL-div between prompted and zero-shot logits.
             **Always kept** even with Proxy-FDA.
      - *Temporal ensembling*: running EMA of text features used at test time.

    For FDA integration:
      - When regularization='proxy_fda' or 'fda', Proxy-FDA replaces the feature
        reg loss.  The logit reg and ensembling remain active.
      - ``features_change_with_input = False`` — text features are the
        representation that changes (same as CoOp).  Image encoder is frozen.

    The ``forward()`` method returns:
      - features: [C, d] current text features (or EMA features at eval)
      - logits:   [B, C] from the prompted (or ensembled) text features.

    ``logit_reg_loss(images, labels)`` computes the KL-div logit regularization
    (caller adds this to the total loss alongside the FDA term).

    Args:
        clip_model:   open_clip CLIP model.
        tokenizer:    open_clip tokenizer.
        class_names:  list of class name strings.
        n_ctx:        prompt length (default 4).
        depth:        number of layers with deep prompts (default: all layers).
        ema_decay:    EMA decay for temporal ensembling (default 0.9995).
    """

    features_change_with_input: bool = False

    def __init__(
        self,
        clip_model: nn.Module,
        tokenizer,
        class_names: List[str],
        n_ctx: int = 4,
        depth: Optional[int] = None,
        ema_decay: float = 0.9995,
    ):
        super().__init__()
        self.n_ctx = n_ctx
        self.n_classes = len(class_names)
        self.ema_decay = ema_decay

        # ── Extract frozen CLIP sub-modules ─────────────────────────
        dtype = clip_model.token_embedding.weight.dtype
        d_model = clip_model.transformer.width
        n_text_layers = clip_model.transformer.layers

        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.text_transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.logit_scale = clip_model.logit_scale
        self.visual = clip_model.visual

        attn_mask = getattr(clip_model, "attn_mask", None)
        if attn_mask is not None:
            self.register_buffer("attn_mask", attn_mask, persistent=False)
        else:
            self.attn_mask = None
        self.text_pool_type = getattr(clip_model, "text_pool_type", "argmax")

        # Freeze everything
        for mod in (self.token_embedding, self.text_transformer,
                    self.ln_final, self.visual):
            _freeze_module(mod)
        self.positional_embedding.requires_grad_(False)
        _freeze_param(self.text_projection)
        self.logit_scale.requires_grad_(False)

        # ── Prompt depth ──────────────────────────────────────────────
        self.depth = depth if depth is not None else n_text_layers

        # ── Deep text prompt tokens ───────────────────────────────────
        self.text_prompts = nn.ParameterList([
            nn.Parameter(torch.randn(n_ctx, d_model, dtype=dtype) * 0.02)
            for _ in range(self.depth)
        ])

        # ── Tokenized class names ─────────────────────────────────────
        prompts_tokenized = tokenizer([name for name in class_names])
        self.register_buffer("_class_token_ids", prompts_tokenized)
        with torch.no_grad():
            class_embs = self.token_embedding(prompts_tokenized)
        self.register_buffer("_class_token_embs", class_embs)

        # ── Frozen zero-shot text features (for logit regularization) ─
        zs_features = self._compute_zeroshot_text_features(
            clip_model, tokenizer, class_names,
        )
        self.register_buffer("_zs_text_features", zs_features)  # [C, d]

        # ── EMA text features (temporal ensembling) ───────────────────
        self.register_buffer("_ema_text_features", zs_features.clone())

    @staticmethod
    @torch.no_grad()
    def _compute_zeroshot_text_features(
        clip_model: nn.Module, tokenizer, class_names: List[str],
    ) -> Tensor:
        templates = [f"a photo of a {name}." for name in class_names]
        tokens = tokenizer(templates)
        device = next(clip_model.parameters()).device
        tokens = tokens.to(device)
        return clip_model.encode_text(tokens).detach()

    # ------------------------------------------------------------------
    # Deep-prompted text encoding
    # ------------------------------------------------------------------

    def _encode_prompted_text_deep(self) -> Tensor:
        """Run text transformer with deep prompt injection at each layer.

        Returns: [C, d] prompted text features.
        """
        device = self.text_prompts[0].device
        C = self.n_classes
        M = self.n_ctx

        class_embs = self._class_token_embs.to(device)
        class_ids = self._class_token_ids.to(device)

        prompt_emb, new_ids = _build_prompted_text(
            self.text_prompts[0], class_embs, class_ids, M,
        )

        pos_emb = self.positional_embedding.to(device)
        x = prompt_emb + pos_emb.unsqueeze(0)

        cast_dtype = self.text_transformer.get_cast_dtype()
        if cast_dtype is not None:
            x = x.to(cast_dtype)

        attn = self.attn_mask.to(device) if self.attn_mask is not None else None

        for layer_idx, block in enumerate(self.text_transformer.resblocks):
            if layer_idx > 0 and layer_idx < self.depth:
                ctx_l = self.text_prompts[layer_idx]
                if cast_dtype is not None:
                    ctx_l = ctx_l.to(cast_dtype)
                ctx_exp = ctx_l.unsqueeze(0).expand(C, -1, -1)
                x = torch.cat([x[:, 0:1, :], ctx_exp, x[:, 1 + M:, :]], dim=1)

            x = block(x, attn_mask=attn)

        x = self.ln_final(x)

        if self.text_pool_type == "argmax":
            eos_idx = new_ids.argmax(dim=-1)
            x = x[torch.arange(C, device=device), eos_idx]
        else:
            x = x[:, 0, :]

        x = _text_projection_forward(self.text_projection, x, device)
        return x

    # ------------------------------------------------------------------
    # EMA update
    # ------------------------------------------------------------------

    @torch.no_grad()
    def update_ema(self) -> None:
        """Update the EMA text features.  Call once per training step."""
        current = self._encode_prompted_text_deep()
        self._ema_text_features.mul_(self.ema_decay).add_(
            current, alpha=1.0 - self.ema_decay,
        )

    # ------------------------------------------------------------------
    # Logit regularization
    # ------------------------------------------------------------------

    def logit_reg_loss(self, images: Tensor) -> Tensor:
        """KL-div between prompted logits and zero-shot logits.

        Both use the same frozen image features and temperature.
        Returns a scalar loss.
        """
        device = images.device
        image_features = self._encode_image(images)  # [B, d]
        img_norm = F.normalize(image_features, dim=1)

        # Prompted logits
        txt_prompted = self._encode_prompted_text_deep()
        txt_norm = F.normalize(txt_prompted, dim=1)
        logit_scale = self.logit_scale.exp()
        logits_prompted = logit_scale * (img_norm @ txt_norm.T)

        # Zero-shot logits
        txt_zs = self._zs_text_features.to(device)
        txt_zs_norm = F.normalize(txt_zs, dim=1)
        logits_zs = logit_scale * (img_norm @ txt_zs_norm.T)

        # KL-div: D_KL(softmax(logits_zs) || softmax(logits_prompted))
        log_p = F.log_softmax(logits_prompted, dim=1)
        q = F.softmax(logits_zs.detach(), dim=1)
        return F.kl_div(log_p, q, reduction="batchmean")

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def forward(self, images: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns (text_features, logits).

        At training: uses current prompted text features.
        At eval: uses EMA text features (temporal ensembling).
        """
        image_features = self._encode_image(images)

        if self.training:
            text_features = self._encode_prompted_text_deep()
        else:
            text_features = self._ema_text_features.to(images.device)

        img_norm = F.normalize(image_features, dim=1)
        txt_norm = F.normalize(text_features, dim=1)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * (img_norm @ txt_norm.T)

        return text_features, logits

    def get_image_features(self, images: Tensor) -> Tensor:
        return self._encode_image(images)

    def _encode_image(self, images: Tensor) -> Tensor:
        with torch.no_grad():
            feats = self.visual(images)
            if isinstance(feats, tuple):
                feats = feats[0]
            if feats.dim() > 2:
                feats = feats.flatten(1)
        return feats.detach()

    def trainable_parameters(self) -> Generator[nn.Parameter, None, None]:
        for p in self.text_prompts:
            yield p
