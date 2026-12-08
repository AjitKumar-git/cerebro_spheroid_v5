"""
CerebroSpheroid V5: Deep Concentric Laminae & Recurrent Deliberation Architecture
==================================================================================

Key Innovations in V5:
1. Affine-Tied Sensory-Motor Dictionary: Eliminates 30M+ redundant lookup parameters
   (W_motor = gamma * W_sensory), raising active compute parameters to >90%.
2. Deep Spheroid Laminae (32 to 48 concentric shells): 2x - 3x radial wave depth.
3. SwiGLU Gated Wave Equations: High-capacity non-linear radial and intra-shell convection.
4. Multi-Head Resonant Arcuate Fasciculus (8 to 16 heads): Scaled dot-product cross-resonance
   with temporal recency biasing.
5. Native Normalized Phase Clock (p_scaled = 2.0): Eliminates static attractor basins from step 0.
6. Contractive Spectral Guard (rho <= 1.0): Quintic Newton-Schulz polar normalization.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint


try:
    from .v5_config import ModelConfigV5, PRESETS_V5
except ImportError:
    from src.v5_config import ModelConfigV5, PRESETS_V5


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f32 * torch.rsqrt(variance + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


class SwiGLU(nn.Module):
    """Swish Gated Linear Unit with channel expansion factor."""

    def __init__(self, in_features: int, hidden_features: Optional[int] = None, out_features: Optional[int] = None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or int(2 * in_features)
        self.fc_gate = nn.Linear(in_features, hidden_features, bias=False)
        self.fc_val = nn.Linear(in_features, hidden_features, bias=False)
        self.fc_down = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_down(F.silu(self.fc_gate(x)) * self.fc_val(x))


def precompute_rope_freqs(dim: int, max_seq_len: int = 32768, theta: float = 500000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precomputes rotary frequency cos and sin tables up to max_seq_len with YaRN-compatible base."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float)
    freqs = torch.outer(t, freqs)  # [max_seq_len, dim // 2]
    cos = torch.cos(freqs).repeat_interleave(2, dim=-1)  # [max_seq_len, dim]
    sin = torch.sin(freqs).repeat_interleave(2, dim=-1)  # [max_seq_len, dim]
    return cos, sin


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    offset: Union[int, torch.Tensor] = 0,
    theta: float = 500000.0,
) -> torch.Tensor:
    """
    Applies Rotary Position Embedding to x shaped [B, H, L, D] or [B, H, 1, D].
    offset may be a scalar int or a 1D per-sample tensor [B]. Dynamically extends
    frequencies if sequence length exceeds the precomputed cache.
    """
    L = x.shape[2]
    if isinstance(offset, torch.Tensor) and offset.dim() >= 1:
        pos_ids = torch.arange(L, device=x.device, dtype=torch.long).unsqueeze(0) + offset.to(device=x.device, dtype=torch.long).unsqueeze(1)  # [B, L]
        max_pos = int(pos_ids.max().item()) + 1 if pos_ids.numel() > 0 else L
        if max_pos > cos.shape[0]:
            new_max = max(max_pos + 1024, cos.shape[0] * 2)
            dim = x.shape[-1]
            cos, sin = precompute_rope_freqs(dim, max_seq_len=new_max, theta=theta)
            cos = cos.to(device=x.device, dtype=x.dtype)
            sin = sin.to(device=x.device, dtype=x.dtype)
        else:
            cos = cos.to(device=x.device, dtype=x.dtype)
            sin = sin.to(device=x.device, dtype=x.dtype)
        c = cos[pos_ids].unsqueeze(1)  # [B, 1, L, D]
        s = sin[pos_ids].unsqueeze(1)
    else:
        off_int = int(offset.item()) if isinstance(offset, torch.Tensor) else int(offset)
        if off_int + L > cos.shape[0]:
            new_max = max(off_int + L + 1024, cos.shape[0] * 2)
            dim = x.shape[-1]
            cos, sin = precompute_rope_freqs(dim, max_seq_len=new_max, theta=theta)
            cos = cos.to(device=x.device, dtype=x.dtype)
            sin = sin.to(device=x.device, dtype=x.dtype)
        c = cos[off_int : off_int + L].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)  # [1, 1, L, D]
        s = sin[off_int : off_int + L].to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    x_rot = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x * c + x_rot * s


KV_CACHE_BUCKETS: Tuple[int, ...] = (64, 128, 256, 512, 1024, 2048)
MEMORY_KV_BUCKETS: Tuple[int, ...] = (0, 64, 128, 192, 256)


def _select_static_bucket(length: int, buckets: Optional[Tuple[int, ...]]) -> int:
    """Rounds `length` up to the smallest static bucket boundary."""
    if not buckets:
        return int(length)
    return next((int(b) for b in buckets if int(b) >= int(length) and int(b) > 0), int(length))


def create_dct_matrix(dim: int, device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthonormal Discrete Cosine Transform (DCT-II) matrix (Parseval energy-conserving)."""
    if device is None:
        device = torch.device("cpu")
    n = torch.arange(dim, device=device, dtype=torch.float32)
    k = torch.arange(dim, device=device, dtype=torch.float32).unsqueeze(1)
    M = torch.cos(math.pi / float(dim) * (n + 0.5) * k)
    M[0, :] = M[0, :] * (1.0 / math.sqrt(float(dim)))
    M[1:, :] = M[1:, :] * math.sqrt(2.0 / float(dim))
    return M.to(dtype)


class MTPHead(nn.Module):
    """
    Multi-Token Prediction Drafting Head (DeepSeek-V3 / Meta MTP).
    Predicts future token t + offset from motor hidden representation and preceding token.
    """

    def __init__(self, surface_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = RMSNorm(surface_dim * 2)
        self.swiglu = SwiGLU(surface_dim * 2, hidden_features=surface_dim * 2, out_features=surface_dim)
        self.norm_out = RMSNorm(surface_dim)
        self.affine_scale = nn.Parameter(torch.ones(surface_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_curr: torch.Tensor,
        prev_token_emb: torch.Tensor,
        tied_w: torch.Tensor,
        temp: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        fused = self.norm(torch.cat([h_curr, prev_token_emb], dim=-1))
        h_next = self.norm_out(h_curr + self.dropout(self.swiglu(fused)))
        h_scaled = (h_next * self.affine_scale) / max(temp, 1e-4)
        logits = F.linear(h_scaled, tied_w)
        return logits, h_next


class ImagePatchStem(nn.Module):
    """
    2D Convolutional Patchify Stem (Retinotopic sensory mapping):
    Converts raw RGB pixel grids [B, 3, H, W] into spatial visual tokens [B, P, visual_dim].
    """

    def __init__(self, patch_size: int = 16, in_channels: int = 3, visual_dim: int = 512):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, visual_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.norm = RMSNorm(visual_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, visual_dim, H', W'] -> [B, P, visual_dim]
        h = self.conv(x).flatten(2).transpose(1, 2)
        return self.norm(h)


class AudioWaveformStem(nn.Module):
    """
    1D Convolutional Acoustic Stem (Tonotopic cochlear mapping):
    Converts raw 16kHz audio waveforms [B, 1, T_samples] or [B, T_samples] into temporal acoustic tokens [B, T_frames, audio_dim].
    Uses 20ms frame resolution (kernel 400, stride 160 at 16kHz).
    """

    def __init__(self, kernel_size: int = 400, stride: int = 160, audio_dim: int = 512):
        super().__init__()
        self.conv = nn.Conv1d(1, audio_dim, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, bias=False)
        self.norm = RMSNorm(audio_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.conv(x).transpose(1, 2)
        return self.norm(h)


class SensoryTransformerBlock(nn.Module):
    """
    Standard pre-norm Transformer self-attention block for deep sensory encoding.
    """
    def __init__(
        self,
        surface_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        use_rope: bool = True,
        rope_theta: float = 500000.0,
    ):
        super().__init__()
        self.surface_dim = surface_dim
        self.num_heads = num_heads
        self.head_dim = surface_dim // num_heads
        self.use_rope = use_rope
        self.rope_theta = rope_theta

        self.norm1 = RMSNorm(surface_dim)
        self.q_proj = nn.Linear(surface_dim, surface_dim, bias=False)
        self.k_proj = nn.Linear(surface_dim, surface_dim, bias=False)
        self.v_proj = nn.Linear(surface_dim, surface_dim, bias=False)
        self.out_proj = nn.Linear(surface_dim, surface_dim, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        self.norm2 = RMSNorm(surface_dim)
        self.swiglu = SwiGLU(surface_dim, hidden_features=surface_dim * 2, out_features=surface_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = False,
        pos_offset: Union[int, torch.Tensor] = 0,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
        return_kv: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope and rope_cos is not None:
            q = apply_rope(q, rope_cos, rope_sin, offset=pos_offset, theta=self.rope_theta)
            k = apply_rope(k, rope_cos, rope_sin, offset=pos_offset, theta=self.rope_theta)

        if attn_mask is not None:
            sdpa_mask = attn_mask
            sdpa_causal = False
        elif is_causal and L > 1:
            sdpa_mask = None
            sdpa_causal = True
        else:
            sdpa_mask = None
            sdpa_causal = False

        ctx = F.scaled_dot_product_attention(
            q, k, v, attn_mask=sdpa_mask, is_causal=sdpa_causal, dropout_p=self.dropout.p if self.training else 0.0
        ).transpose(1, 2).contiguous().view(B, L, D)

        x = x + self.dropout(self.out_proj(ctx))
        x = x + self.dropout(self.swiglu(self.norm2(x)))
        if return_kv:
            return x, (k, v)
        return x

    def forward_cached_step(
        self,
        x: torch.Tensor,
        pos_offset: Union[int, torch.Tensor],
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_slot: int,
        attn_mask: Optional[torch.Tensor] = None,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single-token O(T) sensory self-attention step with in-place KV cache update."""
        B, _, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope and rope_cos is not None:
            q = apply_rope(q, rope_cos, rope_sin, offset=pos_offset, theta=self.rope_theta)
            k = apply_rope(k, rope_cos, rope_sin, offset=pos_offset, theta=self.rope_theta)

        k_cache[:, :, cache_slot : cache_slot + 1, :] = k.to(k_cache.dtype)
        v_cache[:, :, cache_slot : cache_slot + 1, :] = v.to(v_cache.dtype)
        k_view = k_cache[:, :, : cache_slot + 1, :]
        v_view = v_cache[:, :, : cache_slot + 1, :]

        if attn_mask is not None:
            m_view = attn_mask[..., : cache_slot + 1]
            scores = torch.matmul(q.to(k_view.dtype), k_view.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = torch.where(m_view, scores, torch.full_like(scores, -1e4))
            attn_w = F.softmax(scores.float(), dim=-1).to(x.dtype)
            ctx = torch.matmul(attn_w, v_view.to(x.dtype)).transpose(1, 2).contiguous().view(B, 1, D)
        else:
            ctx = F.scaled_dot_product_attention(
                q.to(k_view.dtype), k_view, v_view, is_causal=False, dropout_p=0.0
            ).transpose(1, 2).contiguous().view(B, 1, D)

        x = x + self.dropout(self.out_proj(ctx.to(x.dtype)))
        x = x + self.dropout(self.swiglu(self.norm2(x)))
        return x


class SensoryInputDNNV5(nn.Module):
    """
    Sensory Input DNN V5:
    1. Shared/Tied Embedding Table (vocab_size -> surface_dim).
    2. Deep SwiGLU input mapping.
    3. Multi-Head Key/Value projections for Arcuate Fasciculus cross-resonance.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        surface_dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.0,
        use_self_attn: bool = True,
        num_sensory_layers: int = 1,
        use_rope: bool = True,
        rope_theta: float = 500000.0,
        max_seq_len: int = 4096,
        sensory_position_steps: int = 1024,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.surface_dim = surface_dim
        self.num_heads = num_heads
        self.head_dim = surface_dim // num_heads
        self.use_self_attn = use_self_attn
        self.num_sensory_layers = num_sensory_layers
        self.use_rope = use_rope
        self.rope_theta = rope_theta

        # Primary sensory dictionary (shared with motor emission head via affine tying)
        self.embedding = nn.Embedding(vocab_size, surface_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        # Zero-init positional embedding preserves transferability while restoring token order
        self.pos_embed = nn.Embedding(sensory_position_steps, surface_dim)
        nn.init.zeros_(self.pos_embed.weight)

        # Precompute RoPE rotary frequency cache for sensory self-attention
        if self.use_rope:
            cos, sin = precompute_rope_freqs(self.head_dim, max_seq_len=max_seq_len, theta=rope_theta)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

        # Non-linear input SwiGLU block
        self.swiglu = SwiGLU(surface_dim, hidden_features=surface_dim * 2, out_features=surface_dim)
        self.norm_in = RMSNorm(surface_dim)
        self.norm_out = RMSNorm(surface_dim)
        self.dropout = nn.Dropout(dropout)

        # Multi-Head KV projections for Arcuate Fasciculus
        self.k_proj = nn.Linear(surface_dim, surface_dim, bias=False)
        self.v_proj = nn.Linear(surface_dim, surface_dim, bias=False)

        # Contextual inter-token multi-head self-attention across prompt tokens
        if self.use_self_attn:
            self.ctx_norm = RMSNorm(surface_dim)
            self.q_self = nn.Linear(surface_dim, surface_dim, bias=False)
            self.k_self = nn.Linear(surface_dim, surface_dim, bias=False)
            self.v_self = nn.Linear(surface_dim, surface_dim, bias=False)
            self.out_self = nn.Linear(surface_dim, surface_dim, bias=False)
            nn.init.zeros_(self.out_self.weight)
            if self.num_sensory_layers > 1:
                self.extra_layers = nn.ModuleList([
                    SensoryTransformerBlock(
                        surface_dim=surface_dim,
                        num_heads=num_heads,
                        dropout=dropout,
                        use_rope=use_rope,
                        rope_theta=rope_theta,
                    )
                    for _ in range(self.num_sensory_layers - 1)
                ])
            else:
                self.extra_layers = None
        else:
            self.ctx_norm = None
            self.q_self = None
            self.k_self = None
            self.v_self = None
            self.out_self = None
            self.extra_layers = None

    def forward(
        self,
        input_ids_or_emb: torch.Tensor,
        is_causal: bool = False,
        pos_offset: Union[int, torch.Tensor] = 0,
        attn_mask: Optional[torch.Tensor] = None,
        return_layer_kv: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    ]:
        """
        Accepts integer token IDs [B, L] or soft embedding vectors [B, D] / [B, L, D].
        When `return_layer_kv=True`, runs all sensory self-attention layers even when `L == 1`
        (so BOS populates slot 0 of the sensory KV cache) and additionally returns
        `(layer_k, layer_v)` shaped `[num_sensory_layers, B, H, L, head_dim]` with pre-rotated keys.
        """
        if input_ids_or_emb.dtype in (torch.int32, torch.int64):
            x = self.embedding(input_ids_or_emb)
        else:
            x = input_ids_or_emb

        is_2d = x.dim() == 2
        if is_2d:
            x = x.unsqueeze(1)

        B, L, D = x.shape
        max_p = self.pos_embed.num_embeddings
        if isinstance(pos_offset, torch.Tensor) and pos_offset.dim() >= 1:
            raw_pos = torch.arange(L, device=x.device, dtype=torch.long).unsqueeze(0) + pos_offset.to(device=x.device, dtype=torch.long).unsqueeze(1)  # [B, L]
        else:
            off_val = int(pos_offset.item()) if isinstance(pos_offset, torch.Tensor) else int(pos_offset)
            raw_pos = torch.arange(L, device=x.device, dtype=torch.long) + off_val  # [L]
        if (raw_pos >= max_p).any():
            # Never alias 0 with 1024/2048/... .  Long-context runs rely on
            # RoPE past this learned absolute table; unseen absolute vectors
            # are deliberately zero rather than recycled at a false position.
            pos_ids = raw_pos.clamp(0, max_p - 1)
            in_table = (raw_pos < max_p).to(x.dtype).unsqueeze(-1)
            pos_enc = self.pos_embed(pos_ids) * in_table
        else:
            pos_ids = raw_pos.clamp(0, max_p - 1)
            pos_enc = self.pos_embed(pos_ids)
        if pos_enc.dim() == 2:
            pos_enc = pos_enc.unsqueeze(0)
        x = x + pos_enc.to(x.dtype)
        h = self.norm_in(x)
        h = x + self.dropout(self.swiglu(h))
        flux = self.norm_out(h)

        layer_ks: List[torch.Tensor] = []
        layer_vs: List[torch.Tensor] = []
        run_self_attn = (L > 1) or return_layer_kv

        # Contextual Inter-Token Mixing via Fused FlashAttention (SDPA)
        if run_self_attn and self.use_self_attn and self.out_self is not None:
            h_ctx = self.ctx_norm(flux)
            q_s = self.q_self(h_ctx).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
            k_s = self.k_self(h_ctx).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
            v_s = self.v_self(h_ctx).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
            if self.use_rope and self.rope_cos is not None:
                q_s = apply_rope(q_s, self.rope_cos, self.rope_sin, offset=pos_offset, theta=self.rope_theta)
                k_s = apply_rope(k_s, self.rope_cos, self.rope_sin, offset=pos_offset, theta=self.rope_theta)
            if return_layer_kv:
                layer_ks.append(k_s)
                layer_vs.append(v_s)
            if attn_mask is not None:
                sdpa_mask = attn_mask
                sdpa_causal = False
            elif is_causal and L > 1:
                sdpa_mask = None
                sdpa_causal = True
            else:
                sdpa_mask = None
                sdpa_causal = False

            ctx = F.scaled_dot_product_attention(
                q_s,
                k_s,
                v_s,
                attn_mask=sdpa_mask,
                is_causal=sdpa_causal,
                dropout_p=self.dropout.p if self.training else 0.0,
            ).transpose(1, 2).contiguous().view(B, L, D)
            flux = flux + self.dropout(self.out_self(ctx))

            if self.extra_layers is not None:
                for block in self.extra_layers:
                    if return_layer_kv:
                        flux, (k_l, v_l) = block(
                            flux,
                            is_causal=is_causal,
                            pos_offset=pos_offset,
                            attn_mask=attn_mask,
                            rope_cos=self.rope_cos,
                            rope_sin=self.rope_sin,
                            return_kv=True,
                        )
                        layer_ks.append(k_l)
                        layer_vs.append(v_l)
                    else:
                        flux = block(
                            flux,
                            is_causal=is_causal,
                            pos_offset=pos_offset,
                            attn_mask=attn_mask,
                            rope_cos=self.rope_cos,
                            rope_sin=self.rope_sin,
                        )
                flux = self.norm_out(flux)
        elif return_layer_kv:
            num_l = max(1, int(self.num_sensory_layers))
            for _ in range(num_l):
                z_kv = torch.zeros((B, self.num_heads, L, self.head_dim), device=x.device, dtype=flux.dtype)
                layer_ks.append(z_kv)
                layer_vs.append(z_kv)

        # Multi-Head KV projections: [B, L, D] -> [B, H, L, head_dim]
        k = self.k_proj(flux).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(flux).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        if is_2d:
            flux = flux.squeeze(1)

        if return_layer_kv:
            sens_layer_k = torch.stack([lk.to(flux.dtype) for lk in layer_ks], dim=0)
            sens_layer_v = torch.stack([lv.to(flux.dtype) for lv in layer_vs], dim=0)
            return flux, (k, v), (sens_layer_k, sens_layer_v)

        return flux, (k, v)

    def forward_cached_step(
        self,
        tok_ids: torch.Tensor,
        pos_offset: Union[int, torch.Tensor],
        sens_k_buf: torch.Tensor,
        sens_v_buf: torch.Tensor,
        cache_slot: int,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Single-token O(T) sensory forward pass with in-place causal KV cache updates across
        all `num_sensory_layers` layers, mirroring JAX `_encode_sensory_cached_step` 1:1.

        Args:
            tok_ids: [B, 1] or [B] token IDs
            pos_offset: absolute RoPE & learned position offset (`L_mem + cache_slot`)
            sens_k_buf: pre-allocated [num_sensory_layers, B, H, sens_total_len, head_dim]
            sens_v_buf: pre-allocated [num_sensory_layers, B, H, sens_total_len, head_dim]
            cache_slot: integer write index into `sens_k_buf` / `sens_v_buf`
            valid_mask: optional boolean mask [B, 1, 1, sens_total_len]
        Returns:
            flux: [B, 1, D]
            kv: (k, v) each [B, H, 1, head_dim]
        """
        if tok_ids.dim() == 1:
            tok_ids = tok_ids.unsqueeze(1)
        x = self.embedding(tok_ids)  # [B, 1, D]
        B, _, D = x.shape

        max_p = self.pos_embed.num_embeddings
        if isinstance(pos_offset, torch.Tensor) and pos_offset.dim() >= 1:
            raw_pos = pos_offset.to(device=x.device, dtype=torch.long).unsqueeze(1)  # [B, 1]
        else:
            off_val = int(pos_offset.item()) if isinstance(pos_offset, torch.Tensor) else int(pos_offset)
            raw_pos = torch.tensor([off_val], device=x.device, dtype=torch.long)  # [1]
        pos_ids = raw_pos.clamp(0, max_p - 1)
        in_table = (raw_pos < max_p).to(x.dtype).unsqueeze(-1)
        pos_enc = self.pos_embed(pos_ids) * in_table
        if pos_enc.dim() == 2:
            pos_enc = pos_enc.unsqueeze(0)
        x = x + pos_enc.to(x.dtype)

        h = self.norm_in(x)
        flux = self.norm_out(x + self.dropout(self.swiglu(h)))

        if self.use_self_attn and self.out_self is not None:
            h_ctx = self.ctx_norm(flux)
            q_s = self.q_self(h_ctx).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
            k_s = self.k_self(h_ctx).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
            v_s = self.v_self(h_ctx).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
            if self.use_rope and self.rope_cos is not None:
                q_s = apply_rope(q_s, self.rope_cos, self.rope_sin, offset=pos_offset, theta=self.rope_theta)
                k_s = apply_rope(k_s, self.rope_cos, self.rope_sin, offset=pos_offset, theta=self.rope_theta)

            sens_k_buf[0, :, :, cache_slot : cache_slot + 1, :] = k_s.to(sens_k_buf.dtype)
            sens_v_buf[0, :, :, cache_slot : cache_slot + 1, :] = v_s.to(sens_v_buf.dtype)
            k0_view = sens_k_buf[0, :, :, : cache_slot + 1, :]
            v0_view = sens_v_buf[0, :, :, : cache_slot + 1, :]

            if valid_mask is not None:
                m_view = valid_mask[..., : cache_slot + 1]
                scores = torch.matmul(q_s.to(k0_view.dtype), k0_view.transpose(-1, -2)) / math.sqrt(self.head_dim)
                scores = torch.where(m_view, scores, torch.full_like(scores, -1e4))
                attn_w = F.softmax(scores.float(), dim=-1).to(flux.dtype)
                ctx = torch.matmul(attn_w, v0_view.to(flux.dtype)).transpose(1, 2).contiguous().view(B, 1, D)
            else:
                ctx = F.scaled_dot_product_attention(
                    q_s.to(k0_view.dtype), k0_view, v0_view, is_causal=False, dropout_p=0.0
                ).transpose(1, 2).contiguous().view(B, 1, D)
            flux = flux + self.dropout(self.out_self(ctx.to(flux.dtype)))

            if self.extra_layers is not None:
                for idx, block in enumerate(self.extra_layers):
                    flux = block.forward_cached_step(
                        flux,
                        pos_offset=pos_offset,
                        k_cache=sens_k_buf[idx + 1],
                        v_cache=sens_v_buf[idx + 1],
                        cache_slot=cache_slot,
                        attn_mask=valid_mask,
                        rope_cos=self.rope_cos,
                        rope_sin=self.rope_sin,
                    )
                flux = self.norm_out(flux)

        k = self.k_proj(flux).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(flux).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        return flux, (k, v)


class VolumetricSpheroidCoreV5(nn.Module):
    """
    Volumetric Spheroid Core V5:
    1. 32 to 48 concentric spherical laminae (Shell 0 = Deep Core, Shell K-1 = Surface).
    2. Intra-shell SwiGLU non-linear convection.
    3. Inter-shell bi-directional radial wave propagation with dimension D_r.
    4. Small-world hierarchical axonal shortcut tracts with learnable conductance.
    5. Contractive spectral radius guard (rho <= 1.0) via Polar Newton-Schulz normalization.
    """

    def __init__(
        self,
        num_shells: int = 32,
        surface_dim: int = 768,
        radial_dim: int = 512,
        num_shortcut_tracts: int = 96,
        dropout: float = 0.0,
        use_sparse_mot: bool = True,
        top_k_tracts: int = 24,
        use_laminar_transport: bool = True,
        use_sequential_cascade: bool = False,
        use_bidirectional_tracts: bool = False,
        use_sync_inward_cascade: bool = False,
        use_per_token_efference: bool = False,
    ):
        super().__init__()
        self.num_shells = num_shells
        self.surface_dim = surface_dim
        self.radial_dim = radial_dim
        self.num_shortcut_tracts = num_shortcut_tracts
        self.use_sparse_mot = use_sparse_mot
        self.top_k_tracts = min(top_k_tracts, num_shortcut_tracts)
        self.use_laminar_transport = use_laminar_transport
        self.use_sequential_cascade = use_sequential_cascade
        self.use_sync_inward_cascade = use_sync_inward_cascade
        self.use_per_token_efference = use_per_token_efference

        # Mixture-of-Axonal-Tracts (MoT) dynamic routing gate
        if use_sparse_mot:
            self.tract_router = nn.Linear(surface_dim, num_shortcut_tracts, bias=False)
            nn.init.normal_(self.tract_router.weight, mean=0.0, std=0.02)
        else:
            self.tract_router = None

        # Intra-shell SwiGLU processors per shell
        self.intra_shell_swiglu = nn.ModuleList([
            SwiGLU(surface_dim, hidden_features=surface_dim * 2, out_features=surface_dim)
            for _ in range(num_shells)
        ])
        self.intra_norms = nn.ModuleList([RMSNorm(surface_dim) for _ in range(num_shells)])
        self.shell_gains = nn.Parameter(torch.ones(num_shells) * 0.15)

        # Inter-shell radial wave operators (inward and outward)
        # Projects surface_dim -> radial_dim for deep convection, then back to surface_dim
        self.radial_in_proj = nn.Linear(surface_dim, radial_dim, bias=False)
        self.radial_out_proj = nn.Linear(surface_dim, radial_dim, bias=False)
        self.radial_up = nn.Linear(radial_dim, surface_dim, bias=False)
        self.radial_up_out = nn.Linear(radial_dim, surface_dim, bias=False)
        self.radial_norm = RMSNorm(surface_dim)
        self.radial_mix_scale = nn.Parameter(torch.tensor(0.1))
        self.shortcut_mix_scale = nn.Parameter(torch.tensor(0.05))

        # Inter-shell transition matrices (subject to contractive spectral guard)
        self.w_radial_in = nn.Parameter(torch.randn(num_shells - 1, radial_dim, radial_dim) * (1.0 / math.sqrt(radial_dim)))
        self.w_radial_out = nn.Parameter(torch.randn(num_shells - 1, radial_dim, radial_dim) * (1.0 / math.sqrt(radial_dim)))

        # Laminar-specific directional transport gates (zero-initialized for exact baseline parity)
        if self.use_laminar_transport:
            self.laminar_in_gate = nn.Parameter(torch.zeros(num_shells - 1, dtype=torch.float32))
            self.laminar_out_gate = nn.Parameter(torch.zeros(num_shells - 1, dtype=torch.float32))
        else:
            self.laminar_in_gate = None
            self.laminar_out_gate = None

        # Hierarchical axonal shortcut tracts (small-world wiring)
        src_idx, dst_idx = self._generate_small_world_tracts(num_shells, num_shortcut_tracts, bidirectional=use_bidirectional_tracts)
        self.register_buffer("src_indices", src_idx, persistent=False)
        self.register_buffer("dst_indices", dst_idx, persistent=False)
        self.shortcut_weight = nn.Parameter(torch.randn(num_shortcut_tracts, surface_dim, surface_dim) * (0.05 / math.sqrt(surface_dim)))
        self.shortcut_gate = nn.Parameter(torch.zeros(num_shortcut_tracts))

        # Efference copy projection from motor area back into subcortical core (only when enabled, matching JAX)
        self.efference_gate = nn.Linear(surface_dim, surface_dim, bias=False) if use_per_token_efference else None
        self.dropout = nn.Dropout(dropout)

        # Synchronous inward cascade connectors: M_k(x) = alpha_k * [beta_k * x + (1 - beta_k) * Phi_k(RMSNorm(x))]
        # Direct surface_dim -> surface_dim SwiGLU (no bottleneck), 15 adjacent interfaces (K-1 -> 0)
        if self.use_sync_inward_cascade and num_shells >= 2:
            self.sync_inward_norm = RMSNorm(surface_dim)
            self.sync_inward_phi = nn.ModuleList([
                SwiGLU(surface_dim, hidden_features=surface_dim, out_features=surface_dim)
                for _ in range(num_shells - 1)
            ])
            self.sync_inward_alpha = nn.Parameter(torch.full((num_shells - 1,), 2.0, dtype=torch.float32))
            self.sync_inward_beta = nn.Parameter(torch.full((num_shells - 1,), 1.0, dtype=torch.float32))
        else:
            self.sync_inward_norm = None
            self.sync_inward_phi = None
            self.sync_inward_alpha = None
            self.sync_inward_beta = None

    @staticmethod
    def _generate_small_world_tracts(num_shells: int, num_tracts: int, bidirectional: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Constructs small-world hierarchical axonal wiring between distant concentric shells.

        bidirectional=False restores the canonical baseline wiring (Option A).
        """
        srcs, dsts = [], []
        if not bidirectional:
            for i in range(num_tracts):
                if i % 3 == 0:
                    s = i % max(1, num_shells // 4)
                    d = num_shells - 1 - (i % max(1, num_shells // 4))
                elif i % 3 == 1:
                    s = (i * 2) % num_shells
                    d = (s + num_shells // 2) % num_shells
                else:
                    s = (i * 7) % num_shells
                    d = (i * 13) % num_shells
                    if s == d and num_shells > 1:
                        d = (s + 1) % num_shells
                srcs.append(s)
                dsts.append(d)
            return torch.tensor(srcs, dtype=torch.long), torch.tensor(dsts, dtype=torch.long)

        deep_span = max(1, num_shells // 4)
        for i in range(num_tracts):
            m = i // 3
            if i % 3 == 0:
                # Bidirectional subcortical <-> cortical mantle tracts (even m outward, odd m corticofugal return)
                s_deep = (m // 2) % deep_span
                d_mantle = num_shells - 1 - s_deep
                if d_mantle == s_deep and num_shells > 1:
                    d_mantle = (s_deep + 1) % num_shells
                s, d = (s_deep, d_mantle) if (m % 2 == 0) else (d_mantle, s_deep)
            elif i % 3 == 1:
                # Hierarchical outer-to-inner corticofugal funnel across all shell parities
                s = (num_shells - 1 - m) % num_shells
                if s > 0:
                    d = (s - 1) // 4
                else:
                    d = (num_shells // 2) % num_shells
                    if d == s and num_shells > 1:
                        d = (s + 1) % num_shells
            else:
                # Pseudo-random long-range axonal connections
                s = (i * 7) % num_shells
                d = (i * 13) % num_shells
                if s == d and num_shells > 1:
                    d = (s + 1) % num_shells
            srcs.append(s)
            dsts.append(d)
        return torch.tensor(srcs, dtype=torch.long), torch.tensor(dsts, dtype=torch.long)

    def deliberate_step(self, state: torch.Tensor) -> torch.Tensor:
        """
        Executes a single subconscious recurrent deliberation step across all laminae:
        1. Intra-shell SwiGLU non-linear transform.
        2. Bi-directional radial wave propagation (advection-diffusion).
        3. Long-range axonal shortcut conductance.
        """
        dev_type = state.device.type
        if (
            dev_type in ("cuda", "cpu")
            and torch.is_autocast_enabled(dev_type)
            and torch.get_autocast_dtype(dev_type) == torch.float16
            and self.radial_in_proj.weight.dtype == torch.float32
        ):
            # Evaluate small [B, K, D] radial core in FP32 when FP16 AMP is active:
            # exact-zero initial shells have large RMSNorm(0) Jacobian (~1e3/cycle) that can overflow FP16 (65504).
            with torch.amp.autocast(dev_type, enabled=False):
                return self._deliberate_step_impl(state.float()).to(state.dtype)
        return self._deliberate_step_impl(state)

    def _deliberate_step_impl(self, state: torch.Tensor) -> torch.Tensor:
        B, K, D = state.shape
        rad_scale = torch.clamp(self.radial_mix_scale, 0.01, 1.0).to(state.dtype)
        use_laminar = getattr(self, "use_laminar_transport", True) and hasattr(self, "laminar_in_gate") and self.laminar_in_gate is not None
        if use_laminar:
            tau_in = 2.0 * torch.sigmoid(self.laminar_in_gate).view(1, K - 1, 1).to(state.dtype) * rad_scale
            tau_out = 2.0 * torch.sigmoid(self.laminar_out_gate).view(1, K - 1, 1).to(state.dtype) * rad_scale

        if getattr(self, "use_sync_inward_cascade", False) and self.sync_inward_phi is not None:
            # Full K-1 -> 0 inward cascade within a single thinking cycle, followed by axonal shortcut links:
            # M_k(x) = alpha_k * [beta_k * x + (1 - beta_k) * Phi_k(RMSNorm(x))]
            alphas = torch.sigmoid(self.sync_inward_alpha).to(state.dtype)
            betas = torch.sigmoid(self.sync_inward_beta).to(state.dtype)

            cascaded: List[Optional[torch.Tensor]] = [None] * K
            # Outermost shell K-1 processes its intra-shell SwiGLU first
            s_top = state[:, K - 1, :]
            h_top = self.intra_norms[K - 1](s_top)
            u_top = self.intra_shell_swiglu[K - 1](h_top) * self.shell_gains[K - 1]
            cascaded[K - 1] = s_top + self.dropout(u_top)

            # Cascade inward from K-2 down to 0 through all adjacent interfaces
            for k in range(K - 2, -1, -1):
                x_kp1 = cascaded[k + 1]
                assert x_kp1 is not None
                normed_kp1 = self.sync_inward_norm(x_kp1)
                phi_k = self.sync_inward_phi[k](normed_kp1)
                msg_k = alphas[k] * (betas[k] * x_kp1 + (1.0 - betas[k]) * phi_k)
                s_k = state[:, k, :] + msg_k
                h_k = self.intra_norms[k](s_k)
                u_k = self.intra_shell_swiglu[k](h_k) * self.shell_gains[k]
                cascaded[k] = s_k + self.dropout(u_k)

            work_cascaded = torch.stack([s for s in cascaded if s is not None], dim=1)
            h_comm = self.radial_norm(work_cascaded)
            # Auxiliary bi-directional radial wave propagation at lower strength than the inward cascade (0.25 * rad_scale)
            aux_rad = rad_scale * 0.25
            rad_in = self.radial_in_proj(h_comm[:, 1:, :])
            in_flux = torch.einsum("bkd,kde->bke", rad_in, self.w_radial_in)
            in_up = self.radial_up(in_flux)
            rad_out = self.radial_out_proj(h_comm[:, :-1, :])
            out_flux = torch.einsum("bkd,kde->bke", rad_out, self.w_radial_out)
            out_up = self.radial_up_out(out_flux)
            if use_laminar:
                delta_in = F.pad(0.25 * tau_in * in_up, (0, 0, 0, 1))
                delta_out = F.pad(0.25 * tau_out * out_up, (0, 0, 1, 0))
            else:
                delta_in = F.pad(aux_rad * in_up, (0, 0, 0, 1))
                delta_out = F.pad(aux_rad * out_up, (0, 0, 1, 0))
            state_radial = work_cascaded + delta_in + delta_out
        elif getattr(self, "use_sequential_cascade", False):
            # Sequential K-1 -> 0 Transformer-like shell cascade with identity residual highway
            shells_out: List[Optional[torch.Tensor]] = [None] * K
            for k in range(K - 1, -1, -1):
                s_k = state[:, k, :]
                if k < K - 1:
                    prev_k1 = shells_out[k + 1]
                    assert prev_k1 is not None
                    h_prev = self.radial_norm(prev_k1)
                    rad_in = self.radial_in_proj(h_prev)
                    in_flux = torch.bmm(rad_in.unsqueeze(1), self.w_radial_in[k].unsqueeze(0).expand(B, -1, -1)).squeeze(1)
                    in_up = self.radial_up(in_flux)
                    t_in = tau_in[:, k, :] if use_laminar else rad_scale
                    s_k = s_k + (0.7071 * prev_k1) + (t_in * in_up)
                h_k = self.intra_norms[k](s_k)
                u_k = self.intra_shell_swiglu[k](h_k) * self.shell_gains[k]
                shells_out[k] = s_k + self.dropout(u_k)

            work = torch.stack([s for s in shells_out if s is not None], dim=1)  # [B, K, D]
            h_comm = self.radial_norm(work)
            rad_out = self.radial_out_proj(h_comm[:, :-1, :])
            out_flux = torch.einsum("bkd,kde->bke", rad_out, self.w_radial_out)
            out_up = self.radial_up_out(out_flux)
            delta_out = F.pad((tau_out if use_laminar else rad_scale) * out_up, (0, 0, 1, 0))
            state_radial = work + delta_out
        else:
            # 1. Intra-shell SwiGLU update
            intra_updates = []
            for k in range(K):
                s_k = state[:, k, :]
                h_k = self.intra_norms[k](s_k)
                u_k = self.intra_shell_swiglu[k](h_k) * self.shell_gains[k]
                intra_updates.append(s_k + self.dropout(u_k))
            state_intra = torch.stack(intra_updates, dim=1)  # [B, K, D]

            # 2. Inter-shell radial wave propagation (Pre-Norm preserves inter-shell magnitude hierarchy)
            h_comm = self.radial_norm(state_intra)
            # Inward wave: Shell k+1 -> Shell k
            rad_in = self.radial_in_proj(h_comm[:, 1:, :])   # [B, K-1, Dr]
            in_flux = torch.einsum("bkd,kde->bke", rad_in, self.w_radial_in)  # [B, K-1, Dr]
            in_up = self.radial_up(in_flux)  # [B, K-1, D]

            # Outward wave: Shell k -> Shell k+1 (decoupled radial_up_out projection)
            rad_out = self.radial_out_proj(h_comm[:, :-1, :])  # [B, K-1, Dr]
            out_flux = torch.einsum("bkd,kde->bke", rad_out, self.w_radial_out)  # [B, K-1, Dr]
            out_up = self.radial_up_out(out_flux)  # [B, K-1, D]

            # Assemble radial deltas out-of-place (zero in-place modifications)
            if use_laminar:
                delta_in = F.pad(tau_in * in_up, (0, 0, 0, 1))
                delta_out = F.pad(tau_out * out_up, (0, 0, 1, 0))
            else:
                delta_in = F.pad(rad_scale * in_up, (0, 0, 0, 1))    # [B, K, D], zero padded on Shell K-1
                delta_out = F.pad(rad_scale * out_up, (0, 0, 1, 0))  # [B, K, D], zero padded on Shell 0
            state_radial = state_intra + delta_in + delta_out

        # 3. Mixture-of-Axonal-Tracts (MoT Sparse Small-World Routing)
        conductances = torch.sigmoid(self.shortcut_gate)  # [T]
        src_idx = self.src_indices.to(state.device)
        dst_idx = self.dst_indices.to(state.device)
        if self.use_sparse_mot and self.tract_router is not None and self.top_k_tracts < self.num_shortcut_tracts:
            routing_logits = self.tract_router(state_radial[:, -1, :])  # [B, T]
            topk_scores, topk_indices = torch.topk(routing_logits, self.top_k_tracts, dim=-1)
            routing_weights = F.softmax(topk_scores, dim=-1).to(dtype=routing_logits.dtype)
            routing_mask = torch.zeros_like(routing_logits).scatter_(-1, topk_indices, routing_weights)
            eff_conductances = conductances.unsqueeze(0) * routing_mask  # [B, T]
            src_acts = self.radial_norm(state_radial)[:, src_idx, :]   # [B, T, D]
        else:
            eff_conductances = conductances.view(1, -1)  # [1, T]
            src_acts = h_comm[:, src_idx, :]   # [B, T, D] matches JAX h_rad

        shortcut_flux = torch.einsum("btd,tde->bte", src_acts, self.shortcut_weight) * eff_conductances.unsqueeze(-1)

        # Assemble axonal skip flux out-of-place via single vectorized scatter-add
        sc_scale = torch.clamp(self.shortcut_mix_scale, 0.005, 1.0).to(state_radial.dtype)
        delta_shortcut = torch.zeros_like(state_radial)
        delta_shortcut.index_add_(1, dst_idx, sc_scale * shortcut_flux)
        state_next = state_radial + delta_shortcut

        return state_next

    def step_efference_fast(self, state: torch.Tensor, efference: torch.Tensor) -> torch.Tensor:
        """Vectorized depth-decayed efference feedback across all concentric shells (exact JAX parity)."""
        if self.efference_gate is None:
            return state
        eff_projected = self.efference_gate(F.silu(efference))
        eff_normed = self.radial_norm(eff_projected).to(state.dtype)
        K = state.shape[1]
        if K > 1:
            gamma_0 = 0.15
            gamma_end = 0.02
            decay_rate = math.exp(math.log(gamma_end / gamma_0) / float(max(K - 2, 1)))
            gamma_vals = [gamma_0 * (decay_rate ** k) for k in range(K - 1)] + [0.0]
            if K > 16:
                gamma_vals[15] = 0.0
            gammas = torch.tensor(gamma_vals, device=state.device, dtype=torch.float32).view(1, K, 1).to(state.dtype)
            return (1.0 - gammas) * state + gammas * eff_normed.unsqueeze(1)
        else:
            new_shell0 = 0.85 * state[:, 0, :] + 0.15 * eff_normed
            return new_shell0.unsqueeze(1)

    def inject_efference_copy(self, state: torch.Tensor, efference: torch.Tensor) -> torch.Tensor:
        """Injects motor efference copy directly into Shell 0 out-of-place."""
        if self.efference_gate is None:
            return state
        eff_projected = self.efference_gate(F.silu(efference)).unsqueeze(1)  # [B, 1, D]
        state_new = torch.cat([state[:, :1, :] + eff_projected, state[:, 1:, :]], dim=1)
        return state_new


def _motor_recur_block(
    cur_core: torch.Tensor,
    cur_plan: torch.Tensor,
    gv_c: torch.Tensor,
    ss_c: torch.Tensor,
    sp_rest: torch.Tensor,
    ig1: torch.Tensor,
    ig3: torch.Tensor,
    ig4: torch.Tensor,
    w0s: torch.Tensor,
    sh_w: torch.Tensor,
    wgv_dyn: torch.Tensor,
    w_down: torch.Tensor,
    nw_mid: torch.Tensor,
    p_sc_c: torch.Tensor,
    w_plan_gu: torch.Tensor,
    b_plan_gu: torch.Tensor,
    pd: torch.Tensor,
    pw: torch.Tensor,
    eff_w: torch.Tensor,
    eg_w: torch.Tensor,
    rn_w: torch.Tensor,
    use_efference: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Executes exact per-token (cur_core, cur_plan) motor recurrence over a time block."""
    k_steps = gv_c.shape[1]
    batch_len, d_len = cur_core.shape
    inv_5d = 1.0 / (5 * d_len)
    hs = []
    for t in range(k_steps):
        sp_t = sp_rest + w0s * F.linear(cur_core, sh_w)
        ss_dyn = (
            (ig1 * cur_core).float().pow(2).sum(dim=-1)
            + (ig3 * sp_t).float().pow(2).sum(dim=-1)
            + (ig4 * cur_plan).float().pow(2).sum(dim=-1)
        )
        inv_rms = torch.rsqrt((ss_c[:, t] + ss_dyn) * inv_5d + 1e-6).to(cur_core.dtype).unsqueeze(-1)
        gv = (gv_c[:, t, :] + F.linear(torch.cat([cur_core, cur_plan], dim=-1), wgv_dyn)) * inv_rms
        g, v = gv.chunk(2, dim=-1)
        sw_out = F.linear(F.silu(g) * v, w_down)
        sw32 = sw_out.float()
        h_t = (sw32 * torch.rsqrt(sw32.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw_mid).to(cur_core.dtype)
        hs.append(h_t)
        p_in = torch.cat([h_t, p_sc_c[t].unsqueeze(0).expand(batch_len, -1)], dim=-1)
        pg, pu = F.linear(p_in, w_plan_gu, b_plan_gu).chunk(2, dim=-1)
        cur_plan = torch.clamp(pd * cur_plan + pw * torch.sigmoid(pg) * pu, -50.0, 50.0)
        if use_efference:
            eff = F.linear(F.silu(F.linear(h_t, eff_w)), eg_w)
            eff32 = eff.float()
            eff_normed = (eff32 * torch.rsqrt(eff32.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * rn_w).to(cur_core.dtype)
            cur_core = 0.85 * cur_core + 0.15 * eff_normed
    return torch.stack(hs, dim=1), cur_core, cur_plan


_COMPILED_MOTOR_RECUR_BLOCK = None


def _get_compiled_motor_recur_block():
    """Returns eager recurrent motor block (avoids Python 3.14 inductor worker stalls)."""
    return _motor_recur_block


class PremotorMotorDecoderV5(nn.Module):
    """
    Premotor & Motor Decoder V5:
    1. Multi-shell pooling across all 32 concentric laminae.
    2. Multi-Head Arcuate Fasciculus cross-resonance (8 heads).
    3. Scaled Phase Injection (p_scaled = 2.0).
    4. Executive pre-verbal recurrent plan update.
    5. Affine-Tied dictionary motor head:
       logits = (gamma * W_sensory) @ RMSNorm(h_emit) / tau
    6. Two-tier refractory repetition penalty.
    """

    def __init__(
        self,
        num_shells: int = 32,
        surface_dim: int = 768,
        vocab_size: int = 32000,
        num_heads: int = 8,
        max_phase_steps: int = 1024,
        phase_scale: float = 2.0,
        dropout: float = 0.0,
        use_plan: bool = True,
        use_shell_tap: bool = True,
        use_rope: bool = True,
        rope_theta: float = 500000.0,
        max_seq_len: int = 32768,
        top_k_resonance: int = 16,
        use_tied_embeddings: bool = True,
        use_per_token_efference: bool = False,
        use_centralized_readout: bool = True,
        use_spectral_core_readout: bool = True,
        spectral_band_splits: Optional[Tuple[int, int, int]] = None,
        use_parallel_plan_scan: bool = False,
        use_sync_inward_cascade: bool = False,
    ):
        super().__init__()
        self.num_shells = num_shells
        self.surface_dim = surface_dim
        self.vocab_size = vocab_size
        self.num_heads = num_heads
        self.head_dim = surface_dim // num_heads
        self.max_phase_steps = max_phase_steps
        self.phase_scale = nn.Parameter(torch.tensor(float(phase_scale)))
        self.use_plan = use_plan
        self.use_shell_tap = use_shell_tap
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.top_k_resonance = top_k_resonance
        self.use_tied_embeddings = use_tied_embeddings
        self.use_per_token_efference = use_per_token_efference
        self.use_centralized_readout = use_centralized_readout
        self.use_spectral_core_readout = use_spectral_core_readout
        self.use_parallel_plan_scan = use_parallel_plan_scan
        self.use_sync_inward_cascade = use_sync_inward_cascade

        if spectral_band_splits is not None and sum(spectral_band_splits) == surface_dim:
            self.spectral_band_splits = spectral_band_splits
        else:
            low_d = surface_dim // 4
            mid_d = surface_dim // 2
            high_d = surface_dim - (low_d + mid_d)
            self.spectral_band_splits = (low_d, mid_d, high_d)

        self.spectral_low_dim, self.spectral_mid_dim, self.spectral_high_dim = self.spectral_band_splits

        if self.use_spectral_core_readout:
            dct_mat = create_dct_matrix(surface_dim, torch.device("cpu"), torch.float32)
            self.register_buffer("dct_basis", dct_mat, persistent=False)
            self.spectral_band_gains = nn.Parameter(torch.ones(3, dtype=torch.float32))
            self.spectral_residual_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.spectral_norm = RMSNorm(surface_dim)
        else:
            self.dct_basis = None
            self.spectral_band_gains = None
            self.spectral_residual_gate = None
            self.spectral_norm = None

        # Precompute RoPE rotary frequency cache for 32k+ token horizons
        cos, sin = precompute_rope_freqs(self.head_dim, max_seq_len=max_seq_len, theta=rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        # Premotor normalized temporal phase clock
        self.phase_embed = nn.Embedding(max_phase_steps, surface_dim)
        nn.init.normal_(self.phase_embed.weight, mean=0.0, std=0.02)

        # Multi-Head Arcuate Fasciculus Query & Output Projections
        self.q_proj = nn.Linear(surface_dim, surface_dim, bias=False)
        self.out_proj = nn.Linear(surface_dim, surface_dim, bias=False)
        self.resonance_norm = RMSNorm(surface_dim)

        # Multi-shell pooling weights and projections
        self.shell_score = nn.Parameter(torch.zeros(num_shells))
        self.shell_proj = nn.Linear(surface_dim, surface_dim, bias=False)
        self.shell_scale = nn.Parameter(torch.tensor(0.5))

        # Deep motor integration MLP: [motor_surface, core, resonance, shell_pool, plan] = 5*D -> D
        num_inputs = 5 if use_plan else 4
        fused_dim = surface_dim * num_inputs
        self.input_gate = nn.Parameter(torch.ones(num_inputs))
        self.fused_norm = RMSNorm(fused_dim)
        self.dropout = nn.Dropout(dropout)

        if self.use_tied_embeddings:
            self.motor_swiglu = SwiGLU(fused_dim, hidden_features=surface_dim * 2, out_features=surface_dim)
            self.norm_mid = RMSNorm(surface_dim)
            self.affine_scale = nn.Parameter(torch.ones(surface_dim))
            # Tri-Head Affine Scales for Simultaneous Multi-Head Output:
            # 1. affine_think  : Cognitive Deliberation & Scratchpad (<think>)
            # 2. affine_act    : Tool Actions (Code, Calculator, Tools) (<tool_call>)
            # 3. affine_answer : Conversational Speech & Dialogue (Plain Text)
            self.affine_think = nn.Parameter(torch.ones(surface_dim))
            self.affine_act = nn.Parameter(torch.ones(surface_dim))
            self.affine_answer = nn.Parameter(torch.ones(surface_dim))
            # Temporal Output Router: dynamically decides whether to activate Think, Act, Answer
            self.temporal_router = nn.Linear(surface_dim, 3, bias=True)
            with torch.no_grad():
                self.temporal_router.weight.zero_()
                self.temporal_router.bias.copy_(torch.tensor([0.5, -0.8, 1.0]))
            self.head = None
            self.efference_proj = nn.Linear(surface_dim, surface_dim, bias=False) if use_per_token_efference else None
            plan_in_dim = surface_dim * 2
        else:
            # Untied head mode (standalone output projection)
            self.fc_gate = nn.Linear(fused_dim, surface_dim * 2, bias=False)
            self.fc_val = nn.Linear(fused_dim, surface_dim * 2, bias=False)
            self.norm_mid = RMSNorm(surface_dim * 2)
            self.head = nn.Linear(surface_dim * 2, vocab_size, bias=False)
            self.affine_scale = None
            self.affine_think = None
            self.affine_act = None
            self.affine_answer = None
            self.efference_proj = nn.Linear(surface_dim * 2, surface_dim, bias=False) if use_per_token_efference else None
            plan_in_dim = surface_dim * 3

        # Recurrent Executive Plan synthesis (dead plan_init removed for exact JAX parity)
        if use_plan:
            self.plan_gate = nn.Linear(plan_in_dim, surface_dim, bias=True)
            self.plan_update = nn.Linear(plan_in_dim, surface_dim, bias=False)
            self.plan_decay = nn.Parameter(torch.tensor(0.85))
            self.plan_write = nn.Parameter(torch.tensor(0.15))

        self.temperature_scale = nn.Parameter(torch.tensor(1.0))

        # Two-tier refractory penalty parameters
        self.refractory_decay = nn.Parameter(torch.tensor(0.75))
        self.refractory_strength = nn.Parameter(torch.tensor(1.2))

        # Agentic Persona Steering Vectors (0: Reasoner, 1: Explorer, 2: Concise, 3: Verifier)
        self.persona_embeddings = nn.Parameter(torch.empty(4, surface_dim).normal_(mean=0.0, std=0.05))
        self.persona_scale = nn.Parameter(torch.tensor(0.5))

    def init_plan(self, batch_size: int, device: torch.device, persona_id: Optional[Union[int, torch.Tensor]] = None) -> torch.Tensor:
        plan = torch.zeros(batch_size, self.surface_dim, device=device, dtype=self.persona_embeddings.dtype)
        if persona_id is not None:
            if isinstance(persona_id, torch.Tensor):
                if persona_id.ndim == 0:
                    p_idx = int(persona_id.item()) % self.persona_embeddings.shape[0]
                    plan = plan + (self.persona_scale * self.persona_embeddings[p_idx]).to(plan.dtype)
                else:
                    p_idx = persona_id.long().clamp(0, self.persona_embeddings.shape[0] - 1)
                    plan = plan + (self.persona_scale * self.persona_embeddings[p_idx]).to(plan.dtype)
            else:
                p_idx = int(persona_id) % self.persona_embeddings.shape[0]
                plan = plan + (self.persona_scale * self.persona_embeddings[p_idx]).to(plan.dtype)
        return plan

    def _prepare_phase_vectors(self, steps: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        """Computes normalized scaled temporal phase embeddings in float32 and casts to out_dtype."""
        max_phase = self.phase_embed.weight.shape[0]
        p_idx = torch.clamp(steps, 0, max_phase - 1)
        phase = self.phase_embed(p_idx).float()
        p_norm = phase.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        p_scale = torch.clamp(self.phase_scale.float(), 0.05, 5.0)
        return (phase * (p_scale / p_norm)).to(out_dtype)

    def _parallel_cross_resonance(
        self,
        motor_surface: torch.Tensor,
        sensory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        target_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        target_kv_mask: Optional[torch.Tensor] = None,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        chunk_offset: int = 0,
    ) -> torch.Tensor:
        """Computes causal-prefix Arcuate cross-resonance across a block or full sequence in parallel."""
        if sensory_kv is None:
            return torch.zeros_like(motor_surface)

        B, T_q, D = motor_surface.shape
        prompt_k, prompt_v = sensory_kv
        L_prompt = prompt_k.shape[2]

        if target_kv is not None and target_kv[0].shape[2] > 0:
            t_k, t_v = target_kv
            all_k = torch.cat([prompt_k, t_k], dim=2)
            all_v = torch.cat([prompt_v, t_v], dim=2)
        else:
            t_k = None
            all_k, all_v = prompt_k, prompt_v

        q = self.q_proj(motor_surface).view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)
        if self.use_rope:
            q_att = apply_rope(q, self.rope_cos, self.rope_sin, offset=L_prompt + chunk_offset, theta=self.rope_theta)
            k_att = apply_rope(all_k, self.rope_cos, self.rope_sin, offset=0, theta=self.rope_theta)
        else:
            q_att, k_att = q, all_k

        total_k = all_k.shape[2]
        q_pos = (L_prompt + chunk_offset) + torch.arange(T_q, device=q.device).unsqueeze(1)
        k_pos = torch.arange(total_k, device=q.device).unsqueeze(0)
        prefix_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)

        if prompt_valid_mask is not None or (t_k is not None and target_kv_mask is not None):
            p_valid = (
                prompt_valid_mask.bool()
                if prompt_valid_mask is not None
                else torch.ones(B, L_prompt, dtype=torch.bool, device=q.device)
            )
            # Ensure SDPA always has >=1 valid key per row even for all-pad synthetic prompts
            p_valid = torch.where(p_valid.any(dim=1, keepdim=True), p_valid, torch.ones_like(p_valid))
            if t_k is not None:
                t_valid = (
                    target_kv_mask[:, : t_k.shape[2]].bool()
                    if target_kv_mask is not None
                    else torch.ones(B, t_k.shape[2], dtype=torch.bool, device=q.device)
                )
                k_valid = torch.cat([p_valid, t_valid], dim=1)[:, None, None, :]
            else:
                k_valid = p_valid[:, None, None, :]
            prefix_mask = prefix_mask & k_valid

        if self.top_k_resonance > 0 and total_k > self.top_k_resonance:
            scores = torch.matmul(q_att.to(k_att.dtype), k_att.transpose(-1, -2)) / math.sqrt(self.head_dim)
            scores = torch.where(prefix_mask, scores, torch.full_like(scores, -1e4))
            topk_v, _ = torch.topk(scores, self.top_k_resonance, dim=-1)
            scores = torch.where(scores < topk_v[..., -1, None], torch.full_like(scores, -1e4), scores)
            attn_weights = F.softmax(scores.float(), dim=-1).to(scores.dtype)
            res = torch.matmul(attn_weights, all_v)
        else:
            res = F.scaled_dot_product_attention(
                q_att.to(all_k.dtype),
                k_att,
                all_v,
                attn_mask=prefix_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
            )

        res = res.transpose(1, 2).contiguous().view(B, T_q, D)
        return self.resonance_norm(self.out_proj(res).to(motor_surface.dtype))

    def transform_spectral_core(self, core: torch.Tensor) -> torch.Tensor:
        """Transforms deliberated Shell 0 via orthonormal DCT basis, multi-band filtering, inverse DCT, and residual gating."""
        if not getattr(self, "use_spectral_core_readout", True) or getattr(self, "dct_basis", None) is None:
            return core
        dt = core.dtype
        basis = self.dct_basis.to(dt)
        s_hat = F.linear(core, basis)
        z_low = s_hat[..., :self.spectral_low_dim] * self.spectral_band_gains[0].to(dt)
        z_mid = s_hat[..., self.spectral_low_dim:self.spectral_low_dim + self.spectral_mid_dim] * self.spectral_band_gains[1].to(dt)
        z_high = s_hat[..., self.spectral_low_dim + self.spectral_mid_dim:] * self.spectral_band_gains[2].to(dt)
        filtered_spec = torch.cat([z_low, z_mid, z_high], dim=-1)
        # Invert orthonormal DCT-II back to spatial domain (C^T) before residual addition
        reconstructed = F.linear(filtered_spec, basis.t())
        beta = torch.tanh(self.spectral_residual_gate).to(dt)
        return self.spectral_norm(core + beta * reconstructed)

    def _extract_surface_readout(self, state: torch.Tensor) -> torch.Tensor:
        """Extracts motor surface vector [B, D], reading post-cascade inner shells [1..K//2) when sync inward cascade is active."""
        K = state.shape[1]
        if getattr(self, "use_sync_inward_cascade", False) and K >= 2:
            inner_end = max(2, K // 2)
            inner_shells = state[:, 1:inner_end, :].float()
            if getattr(self, "shell_score", None) is not None and self.shell_score.shape[0] >= inner_end:
                inner_w = F.softmax(self.shell_score[1:inner_end].float(), dim=0).view(1, -1, 1)
                return torch.sum(inner_shells * inner_w, dim=1).to(state.dtype)
            return inner_shells.mean(dim=1).to(state.dtype)
        return state[:, -1, :]

    def forward(
        self,
        state: torch.Tensor,
        sensory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        tied_embedding_weight: torch.Tensor,
        plan: Optional[torch.Tensor] = None,
        refractory_trace: Optional[torch.Tensor] = None,
        step_idx: int = 0,
        auditory_feedback: Optional[torch.Tensor] = None,
        repetition_penalty: float = 1.25,
        return_hidden: bool = False,
        causal_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        causal_kv_mask: Optional[torch.Tensor] = None,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        affine_scale_override: Optional[torch.Tensor] = None,
        keys_pre_rotated: bool = False,
        query_position: Optional[int] = None,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]]:
        """
        Executes a single motor verbalization step:
        Returns:
            adapted_logits: [B, vocab_size]
            efference: [B, surface_dim]
            next_trace: [B, vocab_size]
            next_plan: [B, surface_dim]
            (optional) h_motor: [B, surface_dim]
        """
        B, K, D = state.shape
        surface = self._extract_surface_readout(state)
        core = state[:, 0, :]      # Subcortical core (Shell 0)
        core_transformed = self.transform_spectral_core(core) if getattr(self, "use_centralized_readout", True) else core

        if plan is None and self.use_plan:
            plan = self.init_plan(B, state.device)

        # 1. Scaled Phase Injection: Normalized temporal clock prevents static attractor traps
        p_scaled = self._prepare_phase_vectors(
            torch.tensor(int(step_idx), device=state.device, dtype=torch.long),
            state.dtype,
        )

        if getattr(self, "use_centralized_readout", True):
            core_phase = core_transformed + p_scaled
            query_surface = (core_phase + auditory_feedback.to(state.dtype)) if auditory_feedback is not None else core_phase
            motor_surface = torch.zeros_like(query_surface)
        else:
            motor_surface = surface + p_scaled
            query_surface = (motor_surface + auditory_feedback.to(state.dtype)) if auditory_feedback is not None else motor_surface
        # Note: auditory_feedback (direct t-1 token embedding) detached from motor_surface
        # to eliminate direct token bypass and prevent noise compounding during autoregressive rollout.

        # 2. Multi-Head Arcuate Fasciculus Cross-Resonance (with optional pre-rotated static KV & Top-K Sparsity)
        if sensory_kv is not None:
            keys, values = sensory_kv  # [B, H, L_prompt, head_dim]
            prompt_len_k = keys.shape[2]
            causal_len = 0
            if causal_kv is not None and causal_kv[0].shape[2] > 0:
                c_k, c_v = causal_kv
                causal_len = c_k.shape[2]
                keys = torch.cat([keys, c_k], dim=2)
                values = torch.cat([values, c_v], dim=2)
            L = keys.shape[2]
            q = self.q_proj(query_surface).view(B, self.num_heads, 1, self.head_dim)

            if self.use_rope:
                q_offset = int(prompt_len_k + int(step_idx)) if query_position is None else int(query_position)
                q_rot = apply_rope(q, self.rope_cos, self.rope_sin, offset=q_offset, theta=self.rope_theta)
                k_rot = keys if keys_pre_rotated else apply_rope(keys, self.rope_cos, self.rope_sin, offset=0, theta=self.rope_theta)
            else:
                q_rot, k_rot = q, keys

            # Dot-product cross-resonance: [B, H, 1, L]
            scores = torch.matmul(q_rot.to(keys.dtype), k_rot.transpose(-1, -2)) / math.sqrt(self.head_dim)

            if prompt_valid_mask is not None or (causal_len > 0 and causal_kv_mask is not None):
                prompt_valid = (
                    prompt_valid_mask.bool()
                    if prompt_valid_mask is not None
                    else torch.ones(B, prompt_len_k, dtype=torch.bool, device=scores.device)
                )
                if causal_len > 0:
                    c_valid = (
                        causal_kv_mask[:, :causal_len].bool()
                        if causal_kv_mask is not None
                        else torch.ones(B, causal_len, dtype=torch.bool, device=scores.device)
                    )
                    k_valid = torch.cat([prompt_valid, c_valid], dim=1).view(B, 1, 1, L)
                else:
                    k_valid = prompt_valid.view(B, 1, 1, L)
                scores = torch.where(k_valid, scores, torch.full_like(scores, -1e4))

            # Top-K Sparse Associative Gating (Needle-in-a-Haystack Tethering)
            if self.top_k_resonance > 0 and L > self.top_k_resonance:
                topk_v, _ = torch.topk(scores, self.top_k_resonance, dim=-1)
                min_topk = topk_v[..., -1, None]
                scores = torch.where(scores < min_topk, torch.full_like(scores, -1e4), scores)

            attn_weights = F.softmax(scores.float(), dim=-1).to(scores.dtype)
            res = torch.matmul(attn_weights, values)  # [B, H, 1, head_dim]
            res = res.transpose(1, 2).contiguous().view(B, D)
            resonance = self.resonance_norm(self.out_proj(res).to(motor_surface.dtype))
        else:
            resonance = torch.zeros_like(motor_surface)

        # 3. Multi-Shell Softmax Pooling
        if not getattr(self, "use_centralized_readout", True) and self.use_shell_tap:
            shell_weights = F.softmax(self.shell_score.float(), dim=0).to(motor_surface.dtype).view(1, -1, 1)
            shell_proj = self.shell_proj(state)
            norm_factor = math.sqrt(float(state.shape[1]))
            shell_pool = torch.sum(shell_weights * shell_proj, dim=1) * (self.shell_scale.to(motor_surface.dtype) * norm_factor)
        else:
            shell_pool = torch.zeros_like(core)

        # 4. Deep Motor Integration via SwiGLU (exact parity with JAX emit_step for parallel & sequential plan modes)
        use_par_plan = bool(getattr(self, "use_parallel_plan_scan", False)) and not bool(getattr(self, "use_per_token_efference", False))
        gate = torch.clamp(self.input_gate, -5.0, 5.0).to(motor_surface.dtype)
        fused_components = [
            motor_surface * gate[0],
            core_transformed * gate[1],
            resonance * gate[2],
            shell_pool * gate[3],
        ]
        if self.use_plan and plan is not None:
            fused_components.append(torch.zeros_like(plan) if use_par_plan else (plan * gate[4]))

        fused = self.fused_norm(torch.cat(fused_components, dim=-1))
        if self.use_tied_embeddings:
            h_pre = self.norm_mid(self.motor_swiglu(fused))
        else:
            h_pre = self.norm_mid(F.silu(self.fc_gate(fused)) * self.fc_val(fused))
        h_pre = self.dropout(h_pre)

        # 5. Premotor Recurrent Executive Plan Update
        if self.use_plan and plan is not None:
            phase_batch = p_scaled.unsqueeze(0).expand(B, -1)
            plan_input = torch.cat([h_pre, phase_batch], dim=-1)
            p_gate = torch.sigmoid(self.plan_gate(plan_input))
            p_decay = torch.clamp(self.plan_decay.float(), 0.0, 0.92).to(motor_surface.dtype)
            p_update = self.plan_update(plan_input)
            next_plan = torch.clamp(p_decay * plan + self.plan_write.to(motor_surface.dtype) * p_gate * p_update, -50.0, 50.0)
            h = self.norm_mid(h_pre + gate[4] * plan) if use_par_plan else h_pre
        else:
            next_plan = plan if plan is not None else torch.zeros(B, D, device=state.device, dtype=state.dtype)
            h = h_pre

        # 6. Motor Verbalization Emission Head
        temp = torch.clamp(self.temperature_scale.float(), 0.1, 5.0).to(motor_surface.dtype)
        if self.use_tied_embeddings:
            eff_aff = affine_scale_override.to(motor_surface.dtype) if affine_scale_override is not None else self.affine_scale.to(motor_surface.dtype)
            h_scaled = (h * eff_aff) / temp
            raw_logits = F.linear(h_scaled, tied_embedding_weight.to(motor_surface.dtype))
        else:
            raw_logits = self.head(h) / temp

        # 7. Two-Tier Refractory Repetition Suppression
        if refractory_trace is not None:
            alpha = torch.clamp(self.refractory_strength, 0.1, 5.0)
            # Tier 1: Continuous probability trace subtraction
            tier1_penalty = 3.0 * alpha * refractory_trace

            # Tier 2: Multiplicative repetition discount for tokens with active recent trace
            active_mask = (refractory_trace > 0.02).float()
            rep_scale = torch.where(raw_logits > 0, 1.0 / repetition_penalty, repetition_penalty)
            scaled_logits = raw_logits * (1.0 - active_mask) + (raw_logits * rep_scale) * active_mask
            adapted_logits = scaled_logits - tier1_penalty

            # Update trace with soft probability EMA + hard top-1 refractory pulse
            decay = torch.sigmoid(self.refractory_decay)
            with torch.no_grad():
                current_prob = F.softmax(raw_logits, dim=-1)
                top1_idx = torch.argmax(adapted_logits, dim=-1)
                top1_pulse = F.one_hot(top1_idx, num_classes=self.vocab_size).float()
                next_trace = decay * refractory_trace + (1.0 - decay) * current_prob + 1.0 * top1_pulse
        else:
            adapted_logits, next_trace = raw_logits, None

        efference = self.efference_proj(h) if self.efference_proj is not None else torch.zeros_like(h)
        if return_hidden:
            return adapted_logits, efference, next_trace, next_plan, h
        return adapted_logits, efference, next_trace, next_plan

    def emit_tri_head_logits(
        self,
        h: torch.Tensor,
        tied_embedding_weight: torch.Tensor,
        temp: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Simultaneously computes vocabulary logits across all three cognitive tiers:
          1. logits_think : Deliberation / Reasoning scratchpad (<think>)
          2. logits_act   : Tool actions (Coding, Calculator, Tools) (<tool_call>)
          3. logits_answer: Conversational dialogue / Response (Plain Text)
        """
        tau = temp if temp is not None else float(torch.clamp(self.temperature_scale, 0.1, 5.0).item())
        if self.use_tied_embeddings:
            aff_th = self.affine_scale * self.affine_think if self.affine_think is not None else self.affine_scale
            aff_ac = self.affine_scale * self.affine_act if self.affine_act is not None else self.affine_scale
            aff_an = self.affine_scale * self.affine_answer if self.affine_answer is not None else self.affine_scale

            h_think = (h * aff_th.to(h.dtype)) / tau
            h_act = (h * aff_ac.to(h.dtype)) / tau
            h_answer = (h * aff_an.to(h.dtype)) / tau

            logits_think = F.linear(h_think, tied_embedding_weight.to(h.dtype))
            logits_act = F.linear(h_act, tied_embedding_weight.to(h.dtype))
            logits_answer = F.linear(h_answer, tied_embedding_weight.to(h.dtype))
        else:
            logits_think = self.head(h) / tau
            logits_act = self.head(h) / tau
            logits_answer = self.head(h) / tau
        return logits_think, logits_act, logits_answer

    def compute_temporal_gates(
        self,
        h: torch.Tensor,
        action_trigger: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes dynamic temporal emission probabilities for the three heads:
          1. gate_think  : Deliberation / Reasoning scratchpad (<think>)
          2. gate_act    : Tool Action (Code, Calculator, Tools) (<tool_call>)
          3. gate_answer : Conversational Speech / Response (Plain Text)
        Returns:
          (gate_think, gate_act, gate_answer) as probabilities in [0.0, 1.0]
        """
        if self.temporal_router is None:
            return torch.tensor([0.8], device=h.device), torch.tensor([0.2], device=h.device), torch.tensor([0.95], device=h.device)

        h_feat = h if h.ndim == 2 else h.view(-1, self.surface_dim)
        router_logits = self.temporal_router(h_feat)  # [B, 3]

        if action_trigger is True:
            # Boost action gate if prompt explicitly requests machine execution
            router_logits = router_logits + torch.tensor([0.0, 3.0, 0.0], device=h.device, dtype=h.dtype)
        elif action_trigger is False:
            # Suppress action gate if prompt is purely conversational small talk
            router_logits = router_logits - torch.tensor([0.0, 4.0, 0.0], device=h.device, dtype=h.dtype)

        gates = torch.sigmoid(router_logits)
        return gates[:, 0], gates[:, 1], gates[:, 2]

    def forward_sequence(
        self,
        state: torch.Tensor,
        sensory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        target_feedback: torch.Tensor,
        target_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        tied_embedding_weight: torch.Tensor,
        efference_gate: Optional[nn.Linear],
        radial_norm: RMSNorm,
        plan: Optional[torch.Tensor] = None,
        target_kv_mask: Optional[torch.Tensor] = None,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        eff_core_all: Optional[torch.Tensor] = None,
        surface_all: Optional[torch.Tensor] = None,
        shell_pool_all: Optional[torch.Tensor] = None,
        use_parallel_plan_scan: bool = False,
        per_token_affine: Optional[torch.Tensor] = None,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]]:
        """
        Vectorized Cross-Resonance + Exact Per-Token Core/Plan Motor Recurrence:
        Matches JAX pure teacher-forcing (`is_pure_tf`) 1:1 while computing cross-resonance once via SDPA.
        """
        B, K, D = state.shape
        T_seq = target_feedback.shape[1]
        surface = surface_all[:, 0, :].to(state.dtype) if surface_all is not None else self._extract_surface_readout(state)
        cur_core = eff_core_all[:, 0, :].to(state.dtype) if eff_core_all is not None else state[:, 0, :]
        dt = surface.dtype
        eff_core = self.transform_spectral_core(cur_core) if (eff_core_all is None and getattr(self, "use_centralized_readout", True)) else cur_core

        if plan is None and self.use_plan:
            plan = self.init_plan(B, state.device)
        cur_plan = plan.to(dt) if plan is not None else None

        p_scaled = self._prepare_phase_vectors(torch.arange(T_seq, device=state.device), dt)
        if getattr(self, "use_centralized_readout", True):
            eff_core_seq = eff_core_all.to(dt) if eff_core_all is not None else eff_core.unsqueeze(1).expand(B, T_seq, D)
            query_input = eff_core_seq + p_scaled.unsqueeze(0) + target_feedback.to(dt)
            motor_surface = torch.zeros_like(query_input)
            cur_core = eff_core
        else:
            surf_seq = surface_all.to(dt) if surface_all is not None else surface.unsqueeze(1).expand(B, T_seq, D)
            motor_surface = surf_seq + p_scaled.unsqueeze(0)
            query_input = motor_surface + target_feedback.to(dt)

        resonance = self._parallel_cross_resonance(
            motor_surface=query_input,
            sensory_kv=sensory_kv,
            target_kv=target_kv,
            target_kv_mask=target_kv_mask,
            prompt_valid_mask=prompt_valid_mask,
            chunk_offset=0,
        )

        if not getattr(self, "use_centralized_readout", True) and self.use_shell_tap and K > 1:
            norm_factor = math.sqrt(float(K))
            shell_weights = F.softmax(self.shell_score.float(), dim=0).to(dt)
            shell_scale = self.shell_scale.to(dt) * norm_factor
            shell_proj_rest = self.shell_proj(state[:, 1:, :])
            shell_pool_rest = torch.sum(shell_weights[1:].view(1, -1, 1) * shell_proj_rest, dim=1) * shell_scale
            w0s = shell_weights[0] * shell_scale
        elif not getattr(self, "use_centralized_readout", True) and self.use_shell_tap:
            norm_factor = math.sqrt(float(K))
            shell_weights = F.softmax(self.shell_score.float(), dim=0).to(dt)
            shell_pool_rest = torch.zeros_like(surface)
            w0s = shell_weights[0] * (self.shell_scale.to(dt) * norm_factor)
        else:
            shell_pool_rest = torch.zeros_like(surface)
            w0s = torch.zeros((), device=state.device, dtype=dt)

        gate = torch.clamp(self.input_gate.float(), -5.0, 5.0).to(dt)
        use_par_plan = bool(use_parallel_plan_scan) and not getattr(self, "use_per_token_efference", False)
        can_use_fused_block = (
            not use_par_plan
            and eff_core_all is None
            and shell_pool_all is None
            and self.use_tied_embeddings
            and self.use_plan
            and cur_plan is not None
            and not (self.dropout.p > 0.0 and self.training)
        )

        if use_par_plan:
            eff_core_seq = eff_core_all.to(dt) if eff_core_all is not None else cur_core.unsqueeze(1).expand(B, T_seq, D)
            if shell_pool_all is not None:
                sp_seq = shell_pool_all.to(dt)
            else:
                sp_seq = (shell_pool_rest + w0s * self.shell_proj(cur_core)).unsqueeze(1).expand(B, T_seq, D)
            fused_par = torch.cat([
                gate[0] * motor_surface,
                gate[1] * eff_core_seq,
                gate[2] * resonance,
                gate[3] * sp_seq,
                torch.zeros_like(motor_surface),
            ], dim=-1)
            fused_normed = self.fused_norm(fused_par)
            if self.use_tied_embeddings:
                h_pre = self.norm_mid(self.motor_swiglu(fused_normed))
            else:
                h_pre = self.norm_mid(F.silu(self.fc_gate(fused_normed)) * self.fc_val(fused_normed))
            h_pre = self.dropout(h_pre)
            if self.use_plan and cur_plan is not None:
                phase_bt = p_scaled.unsqueeze(0).expand(B, T_seq, D)
                plan_in = torch.cat([h_pre, phase_bt], dim=-1)
                p_gate = torch.sigmoid(self.plan_gate(plan_in))
                p_upd = self.plan_update(plan_in)
                pd = torch.clamp(self.plan_decay.float(), 0.0, 0.92)
                pw = self.plan_write.to(dt)
                b_seq = (pw * p_gate * p_upd).float()
                # Preserve initial/persona executive plan across all timesteps (exact JAX associative_scan parity)
                if T_seq > 0:
                    b_seq = torch.cat([b_seq[:, :1, :] + (pd * cur_plan.float()).unsqueeze(1), b_seq[:, 1:, :]], dim=1)
                a_seq = pd.expand_as(b_seq).clone()
                # Parallel Hillis-Steele associative scan over time (O(log2 T) depth)
                stride = 1
                while stride < T_seq:
                    a_left = a_seq[:, :-stride, :]
                    b_left = b_seq[:, :-stride, :]
                    a_right = a_seq[:, stride:, :]
                    b_right = b_seq[:, stride:, :]
                    a_seq = torch.cat([a_seq[:, :stride, :], a_right * a_left], dim=1)
                    b_seq = torch.cat([b_seq[:, :stride, :], a_right * b_left + b_right], dim=1)
                    stride <<= 1
                plan_prev = torch.cat([cur_plan.unsqueeze(1).float(), b_seq[:, :-1, :]], dim=1)
                plan_prev = torch.clamp(plan_prev, -50.0, 50.0).to(dt)
                H = self.norm_mid(h_pre + gate[4] * plan_prev)
                cur_plan = torch.clamp(b_seq[:, -1, :], -50.0, 50.0).to(dt)
            else:
                H = h_pre
        elif can_use_fused_block:
            c1 = gate[0] * motor_surface
            c3 = gate[2] * resonance
            ss_const = c1.float().pow(2).sum(dim=-1) + c3.float().pow(2).sum(dim=-1)

            fw = self.fused_norm.weight.to(dt)
            w0, w1, w2, w3, w4 = fw[0:D], fw[D : 2 * D], fw[2 * D : 3 * D], fw[3 * D : 4 * D], fw[4 * D : 5 * D]
            wg_f = self.motor_swiglu.fc_gate.weight.to(dt)
            wv_f = self.motor_swiglu.fc_val.weight.to(dt)

            wgv_0 = torch.cat([wg_f[:, 0:D], wv_f[:, 0:D]], dim=0) * w0.unsqueeze(0)
            wgv_1 = torch.cat([wg_f[:, D : 2 * D], wv_f[:, D : 2 * D]], dim=0) * (gate[1] * w1).unsqueeze(0)
            wgv_2 = torch.cat([wg_f[:, 2 * D : 3 * D], wv_f[:, 2 * D : 3 * D]], dim=0) * w2.unsqueeze(0)
            wgv_3 = torch.cat([wg_f[:, 3 * D : 4 * D], wv_f[:, 3 * D : 4 * D]], dim=0) * (gate[3] * w3).unsqueeze(0)
            wgv_4 = torch.cat([wg_f[:, 4 * D : 5 * D], wv_f[:, 4 * D : 5 * D]], dim=0) * (gate[4] * w4).unsqueeze(0)

            gv_const = (
                F.linear(c1, wgv_0)
                + F.linear(c3, wgv_2)
                + F.linear(shell_pool_rest, wgv_3).unsqueeze(1)
            )
            sh_w = self.shell_proj.weight.to(dt)
            wgv_dyn = torch.cat([wgv_1 + w0s * (wgv_3 @ sh_w), wgv_4], dim=1)
            w_plan_gu = torch.cat([self.plan_gate.weight.to(dt), self.plan_update.weight.to(dt)], dim=0)
            b_plan_gu = torch.cat([self.plan_gate.bias.to(dt), torch.zeros(D, device=state.device, dtype=dt)], dim=0)
            pd = torch.clamp(self.plan_decay.float(), 0.0, 0.92).to(dt)
            pw = self.plan_write.to(dt)
            w_down = self.motor_swiglu.fc_down.weight.to(dt)
            nw_mid = self.norm_mid.weight.float()
            use_eff = getattr(self, "use_per_token_efference", False) and (self.efference_proj is not None) and (efference_gate is not None)
            eff_w = self.efference_proj.weight.to(dt) if use_eff else torch.empty((0, 0), device=state.device, dtype=dt)
            eg_w = efference_gate.weight.to(dt) if use_eff else torch.empty((0, 0), device=state.device, dtype=dt)
            rn_w = radial_norm.weight.float()

            block_size = 8
            use_cuda_compile = state.device.type == "cuda" and T_seq >= 16
            compiled_fn = _get_compiled_motor_recur_block() if use_cuda_compile else _motor_recur_block

            h_chunks = []
            for cs in range(0, T_seq, block_size):
                ce = min(cs + block_size, T_seq)
                blk_fn = compiled_fn if (ce - cs == block_size) else _motor_recur_block
                if self.training and torch.is_grad_enabled() and T_seq > block_size:
                    hc, cur_core, cur_plan = activation_checkpoint(
                        lambda c_c, c_p, gc, sc, ps, fn=blk_fn: fn(
                            c_c, c_p, gc, sc, shell_pool_rest, gate[1], gate[3], gate[4], w0s, sh_w,
                            wgv_dyn, w_down, nw_mid, ps, w_plan_gu, b_plan_gu, pd, pw, eff_w, eg_w, rn_w, use_eff,
                        ),
                        cur_core, cur_plan, gv_const[:, cs:ce, :], ss_const[:, cs:ce], p_scaled[cs:ce],
                        use_reentrant=False,
                    )
                else:
                    hc, cur_core, cur_plan = blk_fn(
                        cur_core, cur_plan, gv_const[:, cs:ce, :], ss_const[:, cs:ce], shell_pool_rest,
                        gate[1], gate[3], gate[4], w0s, sh_w, wgv_dyn, w_down, nw_mid, p_scaled[cs:ce],
                        w_plan_gu, b_plan_gu, pd, pw, eff_w, eg_w, rn_w, use_eff,
                    )
                h_chunks.append(hc)
            H = torch.cat(h_chunks, dim=1)
        else:
            hs = []
            pd = torch.clamp(self.plan_decay.float(), 0.0, 0.92).to(dt) if self.use_plan else None
            pw = self.plan_write.to(dt) if self.use_plan else None
            for t in range(T_seq):
                sp_t = shell_pool_rest + w0s * self.shell_proj(cur_core)
                fused_parts = [
                    motor_surface[:, t, :] * gate[0],
                    cur_core * gate[1],
                    resonance[:, t, :] * gate[2],
                    sp_t * gate[3],
                ]
                if self.use_plan and cur_plan is not None:
                    fused_parts.append(cur_plan * gate[4])
                fused = self.fused_norm(torch.cat(fused_parts, dim=-1))
                if self.use_tied_embeddings:
                    h_t = self.norm_mid(self.motor_swiglu(fused))
                else:
                    h_t = self.norm_mid(F.silu(self.fc_gate(fused)) * self.fc_val(fused))
                h_t = self.dropout(h_t)
                hs.append(h_t)
                if self.use_plan and cur_plan is not None:
                    p_in = torch.cat([h_t, p_scaled[t].unsqueeze(0).expand(B, -1)], dim=-1)
                    cur_plan = torch.clamp(pd * cur_plan + pw * torch.sigmoid(self.plan_gate(p_in)) * self.plan_update(p_in), -50.0, 50.0)
                if getattr(self, "use_per_token_efference", False) and self.efference_proj is not None and efference_gate is not None:
                    eff_proj = efference_gate(F.silu(self.efference_proj(h_t)))
                    eff_normed = radial_norm(eff_proj).to(dt)
                    cur_core = 0.85 * cur_core + 0.15 * eff_normed
            H = torch.stack(hs, dim=1)

        temp = torch.clamp(self.temperature_scale.float(), 0.1, 5.0).to(dt)
        if self.use_tied_embeddings:
            active_aff = per_token_affine.to(dt) if per_token_affine is not None else self.affine_scale.to(dt).view(1, 1, -1)
            H_scaled = (H * active_aff) / temp
            logits = F.linear(H_scaled, tied_embedding_weight.to(dt))
        else:
            logits = self.head(H) / temp

        final_state = torch.cat([cur_core.unsqueeze(1), state[:, 1:, :]], dim=1) if K > 1 else cur_core.unsqueeze(1)
        if return_hidden:
            return logits, final_state, cur_plan, H
        return logits, final_state, cur_plan

    def forward_chunk(
        self,
        state: torch.Tensor,
        sensory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        target_feedback: torch.Tensor,
        target_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        tied_embedding_weight: torch.Tensor,
        plan: Optional[torch.Tensor] = None,
        chunk_offset: int = 0,
        return_hidden: bool = False,
        target_kv_mask: Optional[torch.Tensor] = None,
        prompt_valid_mask: Optional[torch.Tensor] = None,
    ) -> Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Parallel Fused Chunk Motor Decoder:
        Processes an entire chunk of T_chunk tokens in parallel via SDPA and GEMM.
        """
        B, K, D = state.shape
        T_chunk = target_feedback.shape[1]
        surface = self._extract_surface_readout(state)  # [B, D]
        core = state[:, 0, :]      # [B, D]

        if plan is None and self.use_plan:
            plan = self.init_plan(B, state.device)

        p_scaled = self._prepare_phase_vectors(
            torch.arange(chunk_offset, chunk_offset + T_chunk, device=state.device),
            surface.dtype,
        )
        motor_surface = surface.unsqueeze(1) + p_scaled.unsqueeze(0) + target_feedback.to(surface.dtype)

        resonance = self._parallel_cross_resonance(
            motor_surface=motor_surface,
            sensory_kv=sensory_kv,
            target_kv=target_kv,
            target_kv_mask=target_kv_mask,
            prompt_valid_mask=prompt_valid_mask,
            chunk_offset=chunk_offset,
        )

        # 3. Multi-Shell Softmax Pooling
        if self.use_shell_tap:
            norm_factor = math.sqrt(float(state.shape[1]))
            shell_weights = F.softmax(self.shell_score.float(), dim=0).to(motor_surface.dtype).view(1, -1, 1)
            shell_proj = self.shell_proj(state)
            shell_pool = torch.sum(shell_weights * shell_proj, dim=1) * (self.shell_scale.to(motor_surface.dtype) * norm_factor)  # [B, D]
        else:
            shell_pool = torch.zeros_like(surface)

        # 4. Deep Motor Integration via Parallel SwiGLU
        gate = torch.clamp(self.input_gate, -5.0, 5.0).to(motor_surface.dtype)
        core_exp = core.unsqueeze(1).expand(-1, T_chunk, -1)
        shell_exp = shell_pool.unsqueeze(1).expand(-1, T_chunk, -1)
        fused_components = [
            motor_surface * gate[0],
            core_exp * gate[1],
            resonance * gate[2],
            shell_exp * gate[3],
        ]
        if self.use_plan and plan is not None:
            fused_components.append(plan.unsqueeze(1).expand(-1, T_chunk, -1) * gate[4])

        fused = self.fused_norm(torch.cat(fused_components, dim=-1))
        if self.use_tied_embeddings:
            h = self.norm_mid(self.motor_swiglu(fused))
        else:
            h = self.norm_mid(F.silu(self.fc_gate(fused)) * self.fc_val(fused))
        h = self.dropout(h)

        # 5. Parallel Motor Emission Projection
        temp = torch.clamp(self.temperature_scale.float(), 0.1, 5.0).to(motor_surface.dtype)
        if self.use_tied_embeddings:
            h_scaled = (h * self.affine_scale.to(motor_surface.dtype)) / temp
            logits = F.linear(h_scaled, tied_embedding_weight.to(motor_surface.dtype))  # [B, T_chunk, vocab_size]
        else:
            logits = self.head(h) / temp

        efference = self.efference_proj(h) if self.efference_proj is not None else torch.zeros_like(h)
        if return_hidden:
            return logits, efference, h, plan
        return logits, efference, plan


class CerebroSpheroidV5(nn.Module):
    """
    CerebroSpheroid V5: Full Cognitive Recurrent Neural Architecture.
    Integrates Sensory Input DNN V5, Volumetric Spheroid Core V5, and Premotor Motor Decoder V5.
    """

    def __init__(
        self,
        config: Optional[ModelConfigV5] = None,
        vocab_size: int = 32000,
        surface_dim: int = 768,
        radial_dim: int = 512,
        num_shells: int = 32,
        num_shortcut_tracts: int = 96,
        num_heads: int = 8,
        thinking_cycles: int = 4,
        phase_scale: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if config is not None:
            self.config = config
        else:
            self.config = ModelConfigV5(
                vocab_size=vocab_size,
                surface_dim=surface_dim,
                radial_dim=radial_dim,
                num_shells=num_shells,
                num_shortcut_tracts=num_shortcut_tracts,
                num_heads=num_heads,
                thinking_cycles=thinking_cycles,
                phase_scale=phase_scale,
                dropout=dropout,
            )

        # 1. Sensory Front-End
        self.sensory_dnn = SensoryInputDNNV5(
            vocab_size=self.config.vocab_size,
            surface_dim=self.config.surface_dim,
            num_heads=self.config.num_heads,
            dropout=self.config.dropout,
            use_self_attn=getattr(self.config, "use_sensory_self_attn", True),
            num_sensory_layers=getattr(self.config, "num_sensory_layers", 1),
            use_rope=getattr(self.config, "use_rope", True),
            rope_theta=getattr(self.config, "rope_theta", 500000.0),
            max_seq_len=getattr(self.config, "max_seq_len", 4096),
            sensory_position_steps=getattr(self.config, "sensory_position_steps", 1024),
        )

        # 2. Volumetric Recurrent Core (32 to 48 Concentric Laminae with MoT)
        self.volumetric_core = VolumetricSpheroidCoreV5(
            num_shells=self.config.num_shells,
            surface_dim=self.config.surface_dim,
            radial_dim=self.config.radial_dim,
            num_shortcut_tracts=self.config.num_shortcut_tracts,
            dropout=self.config.dropout,
            use_sparse_mot=self.config.use_sparse_mot,
            top_k_tracts=self.config.top_k_tracts,
            use_laminar_transport=getattr(self.config, "use_laminar_transport", True),
            use_sequential_cascade=getattr(self.config, "use_sequential_cascade", False),
            use_bidirectional_tracts=getattr(self.config, "use_bidirectional_tracts", False),
            use_sync_inward_cascade=getattr(self.config, "use_sync_inward_cascade", False),
            use_per_token_efference=getattr(self.config, "use_per_token_efference", False),
        )

        # 3. Premotor Motor Decoder with Affine-Tied Head
        self.motor_decoder = PremotorMotorDecoderV5(
            num_shells=self.config.num_shells,
            surface_dim=self.config.surface_dim,
            vocab_size=self.config.vocab_size,
            num_heads=self.config.num_heads,
            max_phase_steps=self.config.max_phase_steps,
            phase_scale=self.config.phase_scale,
            dropout=self.config.dropout,
            use_plan=self.config.use_plan,
            use_shell_tap=self.config.use_shell_tap,
            use_rope=getattr(self.config, "use_rope", True),
            rope_theta=self.config.rope_theta,
            max_seq_len=self.config.max_seq_len,
            top_k_resonance=self.config.top_k_resonance,
            use_tied_embeddings=getattr(self.config, "use_tied_embeddings", True),
            use_per_token_efference=getattr(self.config, "use_per_token_efference", False),
            use_centralized_readout=getattr(self.config, "use_centralized_readout", True),
            use_spectral_core_readout=getattr(self.config, "use_spectral_core_readout", True),
            spectral_band_splits=getattr(self.config, "spectral_band_splits", None),
            use_parallel_plan_scan=getattr(self.config, "use_parallel_plan_scan", False),
            use_sync_inward_cascade=getattr(self.config, "use_sync_inward_cascade", False),
        )

        # 4. Deliberative Episodic Memory Probing (Subconscious sensory recall)
        if self.config.use_deliberation_probe:
            self.deliberation_probe = nn.Linear(self.config.surface_dim, self.config.surface_dim, bias=False)
            self.deliberation_probe_norm = RMSNorm(self.config.surface_dim)
            self.evidence_core_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        else:
            self.deliberation_probe = None
            self.deliberation_probe_norm = None
            self.evidence_core_gate = None

        # 5. Multi-Token Prediction (MTP) Drafting Heads
        if self.config.num_mtp_heads > 1:
            self.mtp_heads = nn.ModuleList([
                MTPHead(self.config.surface_dim, dropout=self.config.dropout)
                for _ in range(self.config.num_mtp_heads - 1)
            ])
        else:
            self.mtp_heads = nn.ModuleList()

        # 6. Dynamic Halting Gate for Adaptive Deliberation (System-2 Reasoning)
        if self.config.use_adaptive_thinking:
            self.halting_gate = nn.Linear(self.config.surface_dim, 1)
            nn.init.zeros_(self.halting_gate.weight)
            nn.init.constant_(self.halting_gate.bias, -1.5)
        else:
            self.halting_gate = None

        # 7. Multimodal Perceptual Projections (Images, Audio, Continuous Sensors)
        if getattr(self.config, "enable_multimodal", False):
            v_dim = getattr(self.config, "visual_dim", self.config.surface_dim)
            self.image_stem = ImagePatchStem(
                patch_size=getattr(self.config, "image_patch_size", 16),
                in_channels=3,
                visual_dim=v_dim,
            )
            self.audio_stem = AudioWaveformStem(
                kernel_size=400,
                stride=160,
                audio_dim=v_dim,
            )
            self.perceptual_projector = nn.Sequential(
                RMSNorm(v_dim),
                nn.Linear(v_dim, self.config.surface_dim, bias=False),
                SwiGLU(self.config.surface_dim, hidden_features=self.config.surface_dim * 2, out_features=self.config.surface_dim),
                RMSNorm(self.config.surface_dim),
            )
        else:
            self.image_stem = None
            self.audio_stem = None
            self.perceptual_projector = None

        self.current_spheroid_state: Optional[torch.Tensor] = None

    def count_parameters(self) -> Dict[str, int]:
        """Returns detailed parameter breakdown across modules."""
        sensory = sum(p.numel() for p in self.sensory_dnn.parameters())
        if self.perceptual_projector is not None:
            sensory += sum(p.numel() for p in self.perceptual_projector.parameters())
        if self.image_stem is not None:
            sensory += sum(p.numel() for p in self.image_stem.parameters())
        if self.audio_stem is not None:
            sensory += sum(p.numel() for p in self.audio_stem.parameters())
        core = sum(p.numel() for p in self.volumetric_core.parameters())
        motor = sum(p.numel() for p in self.motor_decoder.parameters())
        total = sum(p.numel() for p in self.parameters())
        vocab_lookup = self.sensory_dnn.embedding.weight.numel()
        active_compute = total - vocab_lookup
        return {
            "sensory_dnn": sensory,
            "volumetric_core": core,
            "motor_decoder": motor,
            "total_parameters": total,
            "vocab_lookup": vocab_lookup,
            "active_compute": active_compute,
            "active_compute_percent": round((active_compute / total) * 100, 2),
        }

    def init_spheroid_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initializes empty concentric spherical state: [B, num_shells, surface_dim]."""
        return torch.zeros(
            batch_size,
            self.config.num_shells,
            self.config.surface_dim,
            device=device,
            dtype=self.sensory_dnn.embedding.weight.dtype,
        )

    @staticmethod
    def _recency_weighted_pool(
        flux: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        decay: float = 0.05,
    ) -> torch.Tensor:
        """Order-preserving exponential recency pooling over non-pad sensory tokens."""
        L = flux.shape[1]
        pos = torch.arange(L, device=flux.device, dtype=torch.float32).unsqueeze(0)
        if mask is not None:
            m = mask.float()
            last_pos = torch.max(pos * m, dim=1, keepdim=True)[0]
            weights = torch.exp(decay * (pos - last_pos).clamp(max=0.0)) * m
        else:
            weights = torch.exp(decay * (pos - float(max(L - 1, 0))))
        denom = torch.sum(weights, dim=1, keepdim=True).clamp_min(1.0)
        pooled = torch.sum(flux.float() * weights.unsqueeze(-1), dim=1) / denom
        return pooled.to(flux.dtype)

    def _apply_deliberation_probe(
        self,
        state: torch.Tensor,
        sensory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        cycle: int,
        keys_pre_rotated: bool = False,
    ) -> torch.Tensor:
        """Applies core-driven or mantle subconscious sensory inquiry and dual evidence grounding."""
        if sensory_kv is None or self.deliberation_probe is None:
            return state

        keys, values = sensory_kv
        B, K, D = state.shape
        L_kv = keys.shape[2]

        if getattr(self.config, "use_core_inquiry", True):
            query_vec = state[:, 0, :]
        else:
            query_vec = state.mean(dim=1)

        probe_q = self.deliberation_probe(query_vec).view(B, self.config.num_heads, 1, self.sensory_dnn.head_dim)
        if self.motor_decoder.use_rope:
            q_rot = apply_rope(probe_q, self.motor_decoder.rope_cos, self.motor_decoder.rope_sin, offset=cycle)
            k_rot = keys if keys_pre_rotated else apply_rope(keys, self.motor_decoder.rope_cos, self.motor_decoder.rope_sin, offset=0)
        else:
            q_rot, k_rot = probe_q, keys

        scores = torch.matmul(q_rot.to(keys.dtype), k_rot.transpose(-1, -2)) / math.sqrt(self.sensory_dnn.head_dim)
        if self.config.top_k_resonance > 0 and L_kv > self.config.top_k_resonance:
            topk_v, _ = torch.topk(scores, self.config.top_k_resonance, dim=-1)
            scores = torch.where(scores < topk_v[..., -1, None], torch.full_like(scores, -1e4), scores)

        attn_p = F.softmax(scores.float(), dim=-1).to(scores.dtype)
        retrieved = torch.matmul(attn_p, values).transpose(1, 2).contiguous().view(B, D)
        ret_normed = self.deliberation_probe_norm(retrieved)

        if getattr(self.config, "use_dual_evidence_grounding", True) and hasattr(self, "evidence_core_gate") and self.evidence_core_gate is not None:
            beta_core = torch.tanh(self.evidence_core_gate).to(state.dtype)
            scale = getattr(self.config, "sensory_evidence_core_scale", 0.05)
            state_core = state[:, :1, :] + beta_core * scale * ret_normed.unsqueeze(1)
            state_mantle = state[:, -1:, :] + scale * ret_normed.unsqueeze(1)
            if K > 2:
                return torch.cat([state_core, state[:, 1:-1, :], state_mantle], dim=1)
            else:
                return torch.cat([state_core, state_mantle], dim=1)
        else:
            state_mantle = state[:, -1:, :] + 0.1 * ret_normed.unsqueeze(1)
            return torch.cat([state[:, :-1, :], state_mantle], dim=1)

    def _ground_probe_evidence(self, coupled_s: torch.Tensor, ret_normed: torch.Tensor) -> torch.Tensor:
        """Injects normalized deliberation probe evidence into coupled concentric shells [N, K, D]."""
        K = coupled_s.shape[1]
        if (
            getattr(self.config, "use_dual_evidence_grounding", True)
            and hasattr(self, "evidence_core_gate")
            and self.evidence_core_gate is not None
        ):
            beta_core = torch.tanh(self.evidence_core_gate).to(coupled_s.dtype)
            scale = float(getattr(self.config, "sensory_evidence_core_scale", 0.05))
            state_core = coupled_s[:, :1, :] + beta_core * scale * ret_normed.unsqueeze(1)
            state_mantle = coupled_s[:, -1:, :] + scale * ret_normed.unsqueeze(1)
            if K > 2:
                return torch.cat([state_core, coupled_s[:, 1:-1, :], state_mantle], dim=1)
            return torch.cat([state_core, state_mantle], dim=1)
        state_mantle = coupled_s[:, -1:, :] + 0.1 * ret_normed.unsqueeze(1)
        return torch.cat([coupled_s[:, :-1, :], state_mantle], dim=1)

    def _apply_causal_deliberation_probe_step(
        self,
        coupled_s: torch.Tensor,
        sensory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        causal_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        causal_kv_mask: Optional[torch.Tensor] = None,
        step_idx: int = 0,
        keys_pre_rotated: bool = False,
        query_position: Optional[int] = None,
    ) -> torch.Tensor:
        """Applies single-step causal cross-attention deliberation probe before per-token shell deliberation."""
        if (
            not getattr(self.config, "use_deliberation_probe", False)
            or self.deliberation_probe is None
            or self.deliberation_probe_norm is None
            or sensory_kv is None
        ):
            return coupled_s

        B, K, D = coupled_s.shape
        keys, values = sensory_kv
        prompt_len_k = keys.shape[2]
        causal_len = 0
        if causal_kv is not None and causal_kv[0].shape[2] > 0:
            c_k, c_v = causal_kv
            causal_len = c_k.shape[2]
            keys = torch.cat([keys, c_k], dim=2)
            values = torch.cat([values, c_v], dim=2)
        L = keys.shape[2]

        query_vec = coupled_s[:, 0, :] if getattr(self.config, "use_core_inquiry", True) else coupled_s.mean(dim=1)
        q = self.deliberation_probe(query_vec).view(B, self.config.num_heads, 1, self.sensory_dnn.head_dim)
        if self.motor_decoder.use_rope:
            q_offset = int(prompt_len_k + int(step_idx)) if query_position is None else int(query_position)
            q_rot = apply_rope(
                q,
                self.motor_decoder.rope_cos,
                self.motor_decoder.rope_sin,
                offset=q_offset,
                theta=self.motor_decoder.rope_theta,
            )
            k_rot = (
                keys
                if keys_pre_rotated
                else apply_rope(
                    keys,
                    self.motor_decoder.rope_cos,
                    self.motor_decoder.rope_sin,
                    offset=0,
                    theta=self.motor_decoder.rope_theta,
                )
            )
        else:
            q_rot, k_rot = q, keys

        scores = torch.matmul(q_rot.to(keys.dtype), k_rot.transpose(-1, -2)) / math.sqrt(self.sensory_dnn.head_dim)
        if prompt_valid_mask is not None or (causal_len > 0 and causal_kv_mask is not None):
            p_valid = (
                prompt_valid_mask.bool()
                if prompt_valid_mask is not None
                else torch.ones(B, prompt_len_k, dtype=torch.bool, device=scores.device)
            )
            p_valid = torch.where(p_valid.any(dim=1, keepdim=True), p_valid, torch.ones_like(p_valid))
            if causal_len > 0:
                c_valid = (
                    causal_kv_mask[:, :causal_len].bool()
                    if causal_kv_mask is not None
                    else torch.ones(B, causal_len, dtype=torch.bool, device=scores.device)
                )
                k_valid = torch.cat([p_valid, c_valid], dim=1).view(B, 1, 1, L)
            else:
                k_valid = p_valid.view(B, 1, 1, L)
            scores = torch.where(k_valid, scores, torch.full_like(scores, -1e4))

        if self.config.top_k_resonance > 0 and L > self.config.top_k_resonance:
            topk_v, _ = torch.topk(scores, self.config.top_k_resonance, dim=-1)
            scores = torch.where(scores < topk_v[..., -1, None], torch.full_like(scores, -1e4), scores)

        attn_w = F.softmax(scores.float(), dim=-1).to(scores.dtype)
        retrieved = torch.matmul(attn_w, values).transpose(1, 2).contiguous().view(B, D)
        ret_normed = self.deliberation_probe_norm(retrieved.to(coupled_s.dtype))
        return self._ground_probe_evidence(coupled_s, ret_normed)

    def _compute_causal_deliberation_probe_seq(
        self,
        probe_in: torch.Tensor,
        sensory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        target_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        prompt_valid_mask: Optional[torch.Tensor] = None,
        target_kv_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Computes vectorized causal cross-attention deliberation probe evidence [B, T_q, D] across sequence."""
        if (
            not getattr(self.config, "use_deliberation_probe", False)
            or self.deliberation_probe is None
            or self.deliberation_probe_norm is None
            or sensory_kv is None
        ):
            return None

        B, T_q, D = probe_in.shape
        prompt_k, prompt_v = sensory_kv
        L_prompt = prompt_k.shape[2]
        if target_kv is not None and target_kv[0].shape[2] > 0:
            t_k, t_v = target_kv
            all_k = torch.cat([prompt_k, t_k], dim=2)
            all_v = torch.cat([prompt_v, t_v], dim=2)
        else:
            t_k = None
            all_k, all_v = prompt_k, prompt_v

        q = self.deliberation_probe(probe_in).view(B, T_q, self.config.num_heads, self.sensory_dnn.head_dim).transpose(1, 2)
        if self.motor_decoder.use_rope:
            q_att = apply_rope(
                q,
                self.motor_decoder.rope_cos,
                self.motor_decoder.rope_sin,
                offset=L_prompt,
                theta=self.motor_decoder.rope_theta,
            )
            k_att = apply_rope(
                all_k,
                self.motor_decoder.rope_cos,
                self.motor_decoder.rope_sin,
                offset=0,
                theta=self.motor_decoder.rope_theta,
            )
        else:
            q_att, k_att = q, all_k

        total_k = all_k.shape[2]
        q_pos = L_prompt + torch.arange(T_q, device=q.device).unsqueeze(1)
        k_pos = torch.arange(total_k, device=q.device).unsqueeze(0)
        prefix_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)

        if prompt_valid_mask is not None or (t_k is not None and target_kv_mask is not None):
            p_valid = (
                prompt_valid_mask.bool()
                if prompt_valid_mask is not None
                else torch.ones(B, L_prompt, dtype=torch.bool, device=q.device)
            )
            p_valid = torch.where(p_valid.any(dim=1, keepdim=True), p_valid, torch.ones_like(p_valid))
            if t_k is not None:
                t_valid = (
                    target_kv_mask[:, : t_k.shape[2]].bool()
                    if target_kv_mask is not None
                    else torch.ones(B, t_k.shape[2], dtype=torch.bool, device=q.device)
                )
                k_valid = torch.cat([p_valid, t_valid], dim=1)[:, None, None, :]
            else:
                k_valid = p_valid[:, None, None, :]
            prefix_mask = prefix_mask & k_valid

        if self.config.top_k_resonance > 0 and total_k > self.config.top_k_resonance:
            scores = torch.matmul(q_att.to(k_att.dtype), k_att.transpose(-1, -2)) / math.sqrt(self.sensory_dnn.head_dim)
            scores = torch.where(prefix_mask, scores, torch.full_like(scores, -1e4))
            topk_v, _ = torch.topk(scores, self.config.top_k_resonance, dim=-1)
            scores = torch.where(scores < topk_v[..., -1, None], torch.full_like(scores, -1e4), scores)
            attn_w = F.softmax(scores.float(), dim=-1).to(scores.dtype)
            res = torch.matmul(attn_w, all_v)
        else:
            res = F.scaled_dot_product_attention(
                q_att.to(all_k.dtype),
                k_att,
                all_v,
                attn_mask=prefix_mask,
                dropout_p=0.0,
            )

        res = res.transpose(1, 2).contiguous().view(B, T_q, D)
        return self.deliberation_probe_norm(res.to(probe_in.dtype))

    def _compute_radial_profile(self, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Computes [1, K, 1] radial depth taper; uses balanced [0.5 .. 1.0] for synchronous inward cascade."""
        num_shells = self.config.num_shells
        use_sync = bool(getattr(self.config, "use_sync_inward_cascade", False))
        if use_sync and num_shells > 1:
            prof = 0.5 + 0.5 * (torch.arange(num_shells, device=device, dtype=torch.float32) / float(num_shells - 1))
        else:
            prof = torch.arange(1, num_shells + 1, device=device, dtype=torch.float32) / float(max(1, num_shells))
        return prof.view(1, -1, 1).to(dtype)

    def _check_deliberation_early_halt(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        init_scale: torch.Tensor,
        prev_delta: Optional[torch.Tensor],
        cycle: int,
    ) -> Tuple[bool, torch.Tensor]:
        """Checks full-mantle (or Shell-0-only if centralized) innovation convergence and oscillation halting."""
        use_full_mantle = (not getattr(self.config, "use_core_halting", True)) or (
            not getattr(self.config, "use_centralized_readout", True)
        )
        if use_full_mantle:
            cur_delta = (next_state - state).reshape(state.shape[0], -1)
            scale_ref = init_scale.reshape(state.shape[0], -1).norm(p=2, dim=-1).clamp(min=1e-8)
        else:
            cur_delta = next_state[:, 0, :] - state[:, 0, :]
            scale_ref = init_scale[:, 0, 0].clamp(min=1e-8)

        if cycle == 0:
            return False, cur_delta

        rel_innov = cur_delta.norm(p=2, dim=-1) / scale_ref
        thresh = getattr(self.config, "deliberation_early_halt_thresh", 0.025)
        converged = rel_innov < thresh

        if (
            getattr(self.config, "deliberation_oscillation_halt", True)
            and not converged.all()
            and cycle >= 2
            and prev_delta is not None
        ):
            dot = (cur_delta * prev_delta).sum(dim=-1)
            denom = cur_delta.norm(p=2, dim=-1) * prev_delta.norm(p=2, dim=-1) + 1e-8
            cos_sim = dot / denom
            oscillating = (rel_innov < 2.5 * thresh) & (cos_sim < -0.3)
            converged = converged | oscillating

        return bool(converged.all().item()), cur_delta

    @torch.no_grad()
    def pack_sensory_memory_kv(
        self,
        memory_ids: torch.Tensor,
        pad_id: int = 0,
        memory_buckets: Optional[Tuple[int, ...]] = MEMORY_KV_BUCKETS,
        pre_rotate: bool = True,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """
        Pre-encodes and optionally pre-rotates a Pillar 2 `memory_ids` fact pack into a
        static-bucketed `(k_mem, v_mem)` prefix (`[B, H, L_bucket, head_dim]`) and boolean
        `memory_valid_mask` (`[B, L_bucket]`), mirroring JAX `pack_sensory_memory_kv_jax` 1:1.

        Pass the returned pair to `generate_causal_prefill(..., memory_kv=...,
        memory_valid_mask=..., memory_keys_pre_rotated=pre_rotate)` to reuse across requests
        without re-running `sensory_dnn` or re-rotating keys.
        """
        dev = self.sensory_dnn.embedding.weight.device
        m_ids = memory_ids.to(dev)
        if m_ids.dim() == 1:
            m_ids = m_ids.unsqueeze(0)
        B, Lm = m_ids.shape
        bucket_len = _select_static_bucket(Lm, memory_buckets) if memory_buckets else Lm
        if bucket_len > Lm:
            pad_blk = torch.full((B, bucket_len - Lm), pad_id, dtype=m_ids.dtype, device=dev)
            m_ids = torch.cat([m_ids, pad_blk], dim=1)
        m_valid = m_ids != pad_id
        safe_m = torch.where(m_valid.any(dim=1, keepdim=True), m_valid, torch.ones_like(m_valid))
        _, (k_mem, v_mem) = self.sensory_dnn(
            m_ids,
            pos_offset=0,
            is_causal=False,
            attn_mask=safe_m.unsqueeze(1).unsqueeze(2),
        )
        if pre_rotate and self.motor_decoder.use_rope:
            k_mem = apply_rope(
                k_mem,
                self.motor_decoder.rope_cos,
                self.motor_decoder.rope_sin,
                offset=0,
                theta=self.motor_decoder.rope_theta,
            )
        zero_mask = m_valid[:, None, :, None].to(k_mem.dtype)
        return (k_mem * zero_mask, v_mem * zero_mask), m_valid

    def _prepare_sensory_memory_prefix(
        self,
        batch_size: int,
        device: torch.device,
        pad_id: int = 0,
        memory_ids: Optional[torch.Tensor] = None,
        memory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        memory_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor], int]:
        """
        Prepares pre-RoPE (K_mem, V_mem) of shape [B, H, L_mem, head_dim] and boolean
        memory_valid_mask [B, L_mem] for direct Arcuate Fasciculus Resonance injection.
        """
        if memory_kv is not None:
            k_mem, v_mem = memory_kv
            k_mem = k_mem.to(device)
            v_mem = v_mem.to(device)
            if k_mem.shape[0] == 1 and batch_size > 1:
                k_mem = k_mem.expand(batch_size, -1, -1, -1).contiguous()
                v_mem = v_mem.expand(batch_size, -1, -1, -1).contiguous()
            L_mem = int(k_mem.shape[2])
            if memory_valid_mask is not None:
                m_valid = memory_valid_mask.to(device).bool()
                if m_valid.ndim == 4:
                    m_valid = m_valid.squeeze(1).squeeze(1)
                if m_valid.shape[0] == 1 and batch_size > 1:
                    m_valid = m_valid.expand(batch_size, -1).contiguous()
            else:
                m_valid = torch.ones((batch_size, L_mem), dtype=torch.bool, device=device)
            zero_mask = m_valid[:, None, :, None].to(k_mem.dtype)
            return (k_mem * zero_mask, v_mem * zero_mask), m_valid, L_mem

        if memory_ids is not None and memory_ids.numel() > 0:
            m_ids = memory_ids.to(device)
            if m_ids.ndim == 1:
                m_ids = m_ids.unsqueeze(0)
            if m_ids.shape[0] == 1 and batch_size > 1:
                m_ids = m_ids.expand(batch_size, -1).contiguous()
            m_valid = (m_ids != pad_id) if memory_valid_mask is None else memory_valid_mask.to(device).bool()
            if m_valid.ndim == 4:
                m_valid = m_valid.squeeze(1).squeeze(1)
            if m_valid.shape[0] == 1 and batch_size > 1:
                m_valid = m_valid.expand(batch_size, -1).contiguous()
            safe_m = torch.where(m_valid.any(dim=1, keepdim=True), m_valid, torch.ones_like(m_valid))
            _, (k_mem, v_mem) = self.sensory_dnn(
                m_ids,
                pos_offset=0,
                is_causal=False,
                attn_mask=safe_m.unsqueeze(1).unsqueeze(2),
            )
            zero_mask = m_valid[:, None, :, None].to(k_mem.dtype)
            return (k_mem * zero_mask, v_mem * zero_mask), m_valid, int(m_ids.shape[1])

        return None, None, 0

    def forward(
        self,
        prompts: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        feedback_tokens: Optional[torch.Tensor] = None,
        feedback_is_shifted: bool = True,
        sampling_p: float = 1.0,
        pitfall_prob: float = 0.0,
        pad_id: int = 0,
        target_len: Optional[int] = None,
        perceptual_inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        persona_id: Optional[Union[int, torch.Tensor]] = None,
        deliberation_mode: str = "scheduled",
        interleave_stride: int = 2,
        predictive_gain: float = 0.5,
        alignment_weight: float = 0.1,
        return_hidden_states: bool = False,
        target_weights: Optional[torch.Tensor] = None,
        anchor_token_id: int = 3191,
        anchor_weight: float = 3.5,
        use_anchor_loss: bool = True,
        suppress_premature_act: bool = False,
        act_penalty_weight: float = 0.5,
        memory_ids: Optional[torch.Tensor] = None,
        memory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        memory_valid_mask: Optional[torch.Tensor] = None,
        pure_teacher_forcing: Optional[bool] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Differentiable training rollout engine:
        1. Encodes optional sensory memory prefix + sensory prompt/multimodal inputs into Arcuate KV and centroid.
        2. Sets Shell K-1 (Surface) to prompt centroid.
        3. Executes subconscious deliberation cycles in subcortical core.
        4. Steps through motor emissions with scheduled sampling and thought re-afference.
        Supports deliberation modes: 'teacher_forcing', 'scheduled', 'interleaved', 'dual_pass', 'predictive_coding'.
        """
        if pure_teacher_forcing is True:
            deliberation_mode = "teacher_forcing"
            sampling_p = 1.0
        dev = prompts.device
        t_len = target_len if target_len is not None else (targets.shape[1] if targets is not None else 128)

        # Dual-Pass Twin Resonance: runs teacher-forcing pass and deliberative rollout pass on identical tokens
        if deliberation_mode == "dual_pass" and targets is not None and self.training:
            out_tf = self.forward(
                prompts=prompts,
                targets=targets,
                feedback_tokens=feedback_tokens,
                feedback_is_shifted=feedback_is_shifted,
                sampling_p=1.0,
                pitfall_prob=0.0,
                pad_id=pad_id,
                target_len=target_len,
                perceptual_inputs=perceptual_inputs,
                images=images,
                audio=audio,
                persona_id=persona_id,
                deliberation_mode="teacher_forcing",
                return_hidden_states=True,
                target_weights=target_weights,
                anchor_token_id=anchor_token_id,
                anchor_weight=anchor_weight,
                use_anchor_loss=use_anchor_loss,
                memory_ids=memory_ids,
                memory_kv=memory_kv,
                memory_valid_mask=memory_valid_mask,
            )
            loss_tf, logits_tf, h_tf = out_tf[0], out_tf[1], out_tf[2]

            out_delib = self.forward(
                prompts=prompts,
                targets=targets,
                feedback_tokens=feedback_tokens,
                feedback_is_shifted=feedback_is_shifted,
                sampling_p=sampling_p,
                pitfall_prob=pitfall_prob,
                pad_id=pad_id,
                target_len=target_len,
                perceptual_inputs=perceptual_inputs,
                images=images,
                audio=audio,
                persona_id=persona_id,
                deliberation_mode="scheduled",
                return_hidden_states=True,
                target_weights=target_weights,
                anchor_token_id=anchor_token_id,
                anchor_weight=anchor_weight,
                use_anchor_loss=use_anchor_loss,
                memory_ids=memory_ids,
                memory_kv=memory_kv,
                memory_valid_mask=memory_valid_mask,
            )
            loss_delib, logits_delib, h_delib = out_delib[0], out_delib[1], out_delib[2]

            align_loss = torch.tensor(0.0, device=dev)
            if h_tf is not None and h_delib is not None:
                align_loss = F.mse_loss(h_delib, h_tf.detach())

            total_loss = 0.5 * loss_tf + 0.5 * loss_delib + alignment_weight * align_loss
            if return_hidden_states:
                return total_loss, logits_delib, h_delib
            return total_loss, logits_delib

        # 0. Optional Pillar 2 sensory_kv Memory Prefix Preparation (positions 0 .. L_mem - 1)
        mem_kv, mem_valid_mask, L_mem = self._prepare_sensory_memory_prefix(
            batch_size=prompts.shape[0],
            device=dev,
            pad_id=pad_id,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
        )

        # 1. Sensory Ingestion (Multimodal Images, Audio, Perceptual Flux or Text)
        sensory_tokens_list = []
        if images is not None and self.image_stem is not None:
            sensory_tokens_list.append(self.image_stem(images))
        if audio is not None and self.audio_stem is not None:
            sensory_tokens_list.append(self.audio_stem(audio))
        if perceptual_inputs is not None:
            sensory_tokens_list.append(perceptual_inputs)

        has_perceptual = len(sensory_tokens_list) > 0 and self.perceptual_projector is not None
        if has_perceptual:
            raw_p_flux = torch.cat(sensory_tokens_list, dim=1)  # [B, P_total, visual_dim]
            B_vis, P_vis, _ = raw_p_flux.shape
            prompt_pos_offset = L_mem + P_vis + prompts.shape[1]
            vis_flux = self.perceptual_projector(raw_p_flux)   # [B, P_total, surface_dim]
            if prompts.dim() == 2 and prompts.dtype in (torch.int32, torch.int64):
                txt_emb = self.sensory_dnn.embedding(prompts)  # [B, L, D]
                combined_emb = torch.cat([vis_flux, txt_emb], dim=1)  # [B, P+L, D]
                sensory_flux, sensory_kv = self.sensory_dnn(combined_emb, pos_offset=L_mem)
                vis_mask = torch.ones(B_vis, P_vis, device=dev)
                txt_mask = (prompts != pad_id).float()
                combined_mask = torch.cat([vis_mask, txt_mask], dim=1)
                prompt_valid_mask = combined_mask.bool()
                prompt_centroid = self._recency_weighted_pool(sensory_flux, combined_mask)
                p_pos_idx = torch.arange(combined_mask.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
                last_vp = torch.where(prompt_valid_mask, p_pos_idx, torch.zeros_like(p_pos_idx)).max(dim=1).values
                prompt_pos_offset = L_mem + torch.where(prompt_valid_mask.any(dim=1), last_vp + 1, torch.zeros_like(last_vp))
            else:
                combined_emb = torch.cat([vis_flux, prompts], dim=1)
                sensory_flux, sensory_kv = self.sensory_dnn(combined_emb, pos_offset=L_mem)
                prompt_valid_mask = torch.ones((B_vis, combined_emb.shape[1]), dtype=torch.bool, device=dev) if L_mem > 0 else None
                prompt_centroid = self._recency_weighted_pool(sensory_flux)
            B = B_vis
        else:
            B = prompts.shape[0]
            prompt_pos_offset = L_mem + prompts.shape[1]
            if prompts.dim() == 2:
                prompt_valid_mask = (prompts != pad_id)
                safe_p_valid = torch.where(prompt_valid_mask.any(dim=1, keepdim=True), prompt_valid_mask, torch.ones_like(prompt_valid_mask))
                prompt_attn_mask = safe_p_valid.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
                sensory_flux, sensory_kv = self.sensory_dnn(prompts, pos_offset=L_mem, attn_mask=prompt_attn_mask)
                mask = prompt_valid_mask.float()
                prompt_centroid = self._recency_weighted_pool(sensory_flux, mask)
                p_pos_idx = torch.arange(prompts.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
                last_vp = torch.where(prompt_valid_mask, p_pos_idx, torch.zeros_like(p_pos_idx)).max(dim=1).values
                prompt_pos_offset = L_mem + torch.where(prompt_valid_mask.any(dim=1), last_vp + 1, torch.zeros_like(last_vp))
            else:
                sensory_flux, sensory_kv = self.sensory_dnn(prompts, pos_offset=L_mem)
                prompt_valid_mask = torch.ones((B, prompts.shape[1]), dtype=torch.bool, device=dev) if L_mem > 0 else None
                prompt_centroid = self._recency_weighted_pool(sensory_flux)

        if mem_kv is not None and L_mem > 0:
            sensory_kv = (
                torch.cat([mem_kv[0].to(sensory_kv[0].dtype), sensory_kv[0]], dim=2),
                torch.cat([mem_kv[1].to(sensory_kv[1].dtype), sensory_kv[1]], dim=2),
            )
            if prompt_valid_mask is None:
                prompt_valid_mask = torch.ones((B, sensory_kv[0].shape[2] - L_mem), dtype=torch.bool, device=dev)
            prompt_valid_mask = torch.cat([mem_valid_mask, prompt_valid_mask], dim=1)

        # 2. State Initialization: Radial laminar depth profile ensuring all shells receive signal
        radial_profile = self._compute_radial_profile(dev, dtype=torch.float32)
        state = (prompt_centroid.unsqueeze(1).repeat(1, self.config.num_shells, 1).float() * radial_profile).to(prompt_centroid.dtype)

        # 3. Subconscious Deliberation Cycles with Memory Probing, Contractive State Estimation & Adaptive Halting
        use_sync_cascade = bool(getattr(self.config, "use_sync_inward_cascade", False))
        use_adapt = (not use_sync_cascade) and self.config.use_adaptive_thinking and self.halting_gate is not None
        cycles = self.config.thinking_cycles if use_sync_cascade else (self.config.max_thinking_cycles if use_adapt else self.config.thinking_cycles)
        energy_loss = torch.tensor(0.0, device=dev)
        halt_loss = torch.tensor(0.0, device=dev)
        use_contract = (not use_sync_cascade) and getattr(self.config, "use_contractive_deliberation", True)
        delib_decay = getattr(self.config, "contractive_delib_decay", 0.75)
        init_scale = state.norm(p=2, dim=-1, keepdim=True) + 1e-8
        target_scale = init_scale if getattr(self.config, "preserve_shell_norm_clamp", True) else init_scale.mean(dim=1, keepdim=True)

        if use_adapt:
            accum_state = torch.zeros_like(state)
            cum_p = torch.zeros((B,), device=dev, dtype=torch.float32)

        prev_delta = None
        for cycle in range(cycles):
            state_prev = state.clone() if self.config.use_energy_regularization else None
            state = self._apply_deliberation_probe(state, sensory_kv, cycle)

            raw_next = self.volumetric_core.deliberate_step(state)
            if use_contract:
                alpha = float(delib_decay ** cycle)
                updated = state + alpha * (raw_next - state)
                norm_up = updated.norm(p=2, dim=-1, keepdim=True) + 1e-8
                next_state = (updated / norm_up) * target_scale
            else:
                next_state = raw_next

            if state_prev is not None:
                energy_loss = energy_loss + torch.mean((next_state - state_prev) ** 2)

            if use_adapt:
                core_state = next_state[:, 0, :] if getattr(self.config, "use_core_halting", True) else next_state.mean(dim=1)
                halt_prob = torch.sigmoid(self.halting_gate(core_state)).squeeze(-1)  # [B]
                halt_loss = halt_loss + halt_prob.mean()
                is_last = (cycle == cycles - 1)
                rem_p = (1.0 - cum_p).clamp(min=0.0)
                early_halt_gate = (not self.training) and bool((halt_prob > self.config.thinking_halt_threshold).all().item())
                step_weight = rem_p if (is_last or early_halt_gate) else torch.minimum(halt_prob.float(), rem_p)
                cum_p = cum_p + step_weight
                accum_state = accum_state + step_weight.view(B, 1, 1).to(state.dtype) * next_state
                if early_halt_gate:
                    state = next_state
                    break

            if not self.training and use_contract:
                should_halt, prev_delta = self._check_deliberation_early_halt(state, next_state, init_scale, prev_delta, cycle)
                if should_halt:
                    state = next_state
                    break

            state = next_state

        if use_adapt:
            norm_factor = cum_p.view(B, 1, 1).clamp(min=1e-6)
            state = (accum_state / norm_factor.to(accum_state.dtype)).to(state.dtype)
            if use_contract:
                norm_final = state.norm(p=2, dim=-1, keepdim=True) + 1e-8
                state = (state / norm_final) * target_scale

        # Pre-embed aligned previous-token feedback (prev_tokens[:, t] feeds step t predicting targets[:, t])
        prev_tokens = None
        if feedback_tokens is not None:
            fb_slice = feedback_tokens[:, :t_len]
            if feedback_is_shifted:
                prev_tokens = fb_slice
            else:
                pad_col = torch.full((B, 1), -100, dtype=fb_slice.dtype, device=dev)
                prev_tokens = torch.cat([pad_col, fb_slice[:, : max(0, t_len - 1)]], dim=1)[:, :t_len]
        elif targets is not None:
            tgt_slice = targets[:, :t_len]
            pad_col = torch.full((B, 1), -100, dtype=tgt_slice.dtype, device=dev)
            prev_tokens = torch.cat([pad_col, tgt_slice[:, : max(0, t_len - 1)]], dim=1)[:, :t_len]

        if prev_tokens is not None:
            safe_feedback = torch.clamp(prev_tokens, min=0)
            fb_valid_mask = prev_tokens >= 0
            fb_len = safe_feedback.shape[1]
            causal_2d = torch.tril(torch.ones((fb_len, fb_len), dtype=torch.bool, device=dev))
            comb_mask = causal_2d.unsqueeze(0).unsqueeze(0) & fb_valid_mask.unsqueeze(1).unsqueeze(2)
            row_has_any = comb_mask.any(dim=-1, keepdim=True)
            diag_mask = torch.eye(fb_len, dtype=torch.bool, device=dev).unsqueeze(0).unsqueeze(0)
            fb_attn_mask = torch.where(row_has_any, comb_mask, diag_mask)
            tf_flux, (tf_keys, tf_values) = self.sensory_dnn(
                safe_feedback, is_causal=True, pos_offset=prompt_pos_offset, attn_mask=fb_attn_mask
            )
            tf_flux = tf_flux * fb_valid_mask.unsqueeze(-1).to(tf_flux.dtype)
        else:
            tf_flux = None
            tf_keys = None
            tf_values = None
            fb_valid_mask = None

        # 4. Motor Emission Engine (Vectorized Cross-Resonance + Per-Token Recurrence vs Sequential)
        plan = self.motor_decoder.init_plan(B, dev, persona_id=persona_id) if self.config.use_plan else None
        tied_w = self.sensory_dnn.embedding.weight

        use_per_tok_eff = bool(getattr(self.config, "use_per_token_efference", False))
        use_fast_tf = (
            targets is not None
            and not getattr(self, "force_sequential", False)
            and self.config.num_shells >= 2
            and not use_per_tok_eff
            and tf_flux is not None
            and (sampling_p >= 1.0 - 1e-6)
            and deliberation_mode in ("teacher_forcing", "scheduled")
        )
        has_mtp = len(self.mtp_heads) > 0 and targets is not None
        need_hidden = has_mtp or return_hidden_states

        # Compute non-leaking tri-head per-token affine scale modulation (1:1 parity with JAX training_rollout)
        per_token_affine = None
        if (
            self.motor_decoder.use_tied_embeddings
            and self.motor_decoder.affine_scale is not None
            and self.motor_decoder.affine_think is not None
            and self.motor_decoder.affine_act is not None
            and self.motor_decoder.affine_answer is not None
        ):
            th_start = getattr(self.config, "think_token_id", None) or 29
            th_end = getattr(self.config, "think_end_token_id", None) or 30
            act_start = getattr(self.config, "tool_token_id", None) or getattr(self.config, "act_token_id", None) or 31
            act_end = getattr(self.config, "tool_end_token_id", None) or getattr(self.config, "act_end_token_id", None) or 32
            aff_base = self.motor_decoder.affine_scale.to(state.dtype).view(1, 1, -1)
            if prev_tokens is not None:
                if prompts is not None and prompts.dim() == 2:
                    prompt_th_unclosed = (prompts == th_start).sum(dim=-1) > (prompts == th_end).sum(dim=-1)
                    prompt_ac_unclosed = (prompts == act_start).sum(dim=-1) > (prompts == act_end).sum(dim=-1)
                else:
                    prompt_th_unclosed = torch.zeros((B,), dtype=torch.bool, device=dev)
                    prompt_ac_unclosed = torch.zeros((B,), dtype=torch.bool, device=dev)
                th_depth = torch.cumsum((prev_tokens == th_start).int() - (prev_tokens == th_end).int(), dim=-1) + prompt_th_unclosed.unsqueeze(1).int()
                ac_depth = torch.cumsum((prev_tokens == act_start).int() - (prev_tokens == act_end).int(), dim=-1) + prompt_ac_unclosed.unsqueeze(1).int()
                in_th = th_depth > 0
                in_ac = ac_depth > 0
                in_an = (~in_th) & (~in_ac)
                head_mod = (
                    in_th.unsqueeze(-1).to(state.dtype) * self.motor_decoder.affine_think.to(state.dtype).view(1, 1, -1)
                    + in_ac.unsqueeze(-1).to(state.dtype) * self.motor_decoder.affine_act.to(state.dtype).view(1, 1, -1)
                    + in_an.unsqueeze(-1).to(state.dtype) * self.motor_decoder.affine_answer.to(state.dtype).view(1, 1, -1)
                )
                per_token_affine = aff_base * head_mod
            else:
                per_token_affine = aff_base * self.motor_decoder.affine_answer.to(state.dtype).view(1, 1, -1)

        if use_fast_tf:
            eff_core_all, surface_all, shell_pool_all = None, None, None
            if getattr(self.config, "use_sensory_core_coupling", False):
                K = state.shape[1]
                tf_seq = tf_flux[:, :t_len, :].to(state.dtype)
                rad_prof = radial_profile.to(state.dtype)
                tot_bt = B * t_len
                base_s_flat = state.unsqueeze(1).expand(B, t_len, K, self.config.surface_dim).reshape(tot_bt, K, self.config.surface_dim)
                tf_flat = tf_seq.reshape(tot_bt, self.config.surface_dim)
                c_chunk = 512
                ec_chunks, sf_chunks, sp_chunks = [], [], []
                use_cent = getattr(self.config, "use_centralized_readout", True)
                use_stap = getattr(self.config, "use_shell_tap", True) and (not use_cent)
                sh_w = F.softmax(self.motor_decoder.shell_score.float(), dim=0).to(state.dtype) if use_stap else None
                sh_scale = (self.motor_decoder.shell_scale.to(state.dtype) * math.sqrt(float(K))) if use_stap else None
                if getattr(self.config, "use_core_inquiry", True):
                    probe_in_seq = state[:, 0, :].unsqueeze(1) + (0.1 * tf_seq * rad_prof[0, 0, 0])
                else:
                    probe_in_seq = state.mean(dim=1, keepdim=True) + (0.1 * tf_seq * rad_prof.mean())
                probe_seq = self._compute_causal_deliberation_probe_seq(
                    probe_in=probe_in_seq,
                    sensory_kv=sensory_kv,
                    target_kv=(tf_keys[:, :, :t_len, :], tf_values[:, :, :t_len, :]) if tf_keys is not None else None,
                    prompt_valid_mask=prompt_valid_mask,
                    target_kv_mask=fb_valid_mask[:, :t_len] if fb_valid_mask is not None else None,
                )
                probe_flat = probe_seq.reshape(tot_bt, self.config.surface_dim) if probe_seq is not None else None
                for cs in range(0, tot_bt, c_chunk):
                    ce = min(cs + c_chunk, tot_bt)
                    coupled = base_s_flat[cs:ce] + (0.1 * tf_flat[cs:ce].unsqueeze(1) * rad_prof)
                    if probe_flat is not None:
                        coupled = self._ground_probe_evidence(coupled, probe_flat[cs:ce])
                    st_out = self.volumetric_core.deliberate_step(coupled)
                    c0 = self.motor_decoder.transform_spectral_core(st_out[:, 0, :]) if use_cent else st_out[:, 0, :]
                    sf = self.motor_decoder._extract_surface_readout(st_out)
                    if use_stap:
                        sp = torch.sum(sh_w.view(1, -1, 1) * self.motor_decoder.shell_proj(st_out), dim=1) * sh_scale
                    else:
                        sp = torch.zeros_like(sf)
                    ec_chunks.append(c0)
                    sf_chunks.append(sf)
                    sp_chunks.append(sp)
                eff_core_all = torch.cat(ec_chunks, dim=0).reshape(B, t_len, self.config.surface_dim)
                surface_all = torch.cat(sf_chunks, dim=0).reshape(B, t_len, self.config.surface_dim)
                shell_pool_all = torch.cat(sp_chunks, dim=0).reshape(B, t_len, self.config.surface_dim)

            use_par_plan = bool(getattr(self.config, "use_parallel_plan_scan", False))
            if need_hidden:
                logits_stacked, state, plan, H = self.motor_decoder.forward_sequence(
                    state=state,
                    sensory_kv=sensory_kv,
                    target_feedback=tf_flux[:, :t_len, :],
                    target_kv=(tf_keys[:, :, :t_len, :], tf_values[:, :, :t_len, :]) if tf_keys is not None else None,
                    tied_embedding_weight=tied_w,
                    efference_gate=self.volumetric_core.efference_gate,
                    radial_norm=self.volumetric_core.radial_norm,
                    plan=plan,
                    target_kv_mask=fb_valid_mask[:, :t_len] if fb_valid_mask is not None else None,
                    prompt_valid_mask=prompt_valid_mask,
                    return_hidden=True,
                    eff_core_all=eff_core_all,
                    surface_all=surface_all,
                    shell_pool_all=shell_pool_all,
                    use_parallel_plan_scan=use_par_plan,
                    per_token_affine=per_token_affine,
                )
            else:
                logits_stacked, state, plan = self.motor_decoder.forward_sequence(
                    state=state,
                    sensory_kv=sensory_kv,
                    target_feedback=tf_flux[:, :t_len, :],
                    target_kv=(tf_keys[:, :, :t_len, :], tf_values[:, :, :t_len, :]) if tf_keys is not None else None,
                    tied_embedding_weight=tied_w,
                    efference_gate=self.volumetric_core.efference_gate,
                    radial_norm=self.volumetric_core.radial_norm,
                    plan=plan,
                    target_kv_mask=fb_valid_mask[:, :t_len] if fb_valid_mask is not None else None,
                    prompt_valid_mask=prompt_valid_mask,
                    return_hidden=False,
                    eff_core_all=eff_core_all,
                    surface_all=surface_all,
                    shell_pool_all=shell_pool_all,
                    use_parallel_plan_scan=use_par_plan,
                    per_token_affine=per_token_affine,
                )
                H = None
        else:
            # Sequential rollout for scheduled sampling, free generation, or test unrolling
            refractory = None if targets is not None else torch.zeros(B, self.config.vocab_size, device=dev, dtype=state.dtype)
            rep_penalty = 1.0 if targets is not None else 1.25
            prev_thought = torch.zeros(B, self.config.surface_dim, device=dev, dtype=state.dtype)
            all_logits = []
            all_h = [] if need_hidden else None
            pred_loss_total = torch.tensor(0.0, device=dev)
            use_core_coupling = bool(getattr(self.config, "use_sensory_core_coupling", False))
            rad_prof_seq = radial_profile.to(state.dtype)

            for t in range(t_len):
                if tf_flux is not None:
                    tf_aud = tf_flux[:, t, :]
                    if deliberation_mode == "interleaved":
                        # Alternating: odd steps deliberate from prior thought, even steps anchor from ground truth
                        if t % interleave_stride == 1:
                            auditory_in = sampling_p * tf_aud + (1.0 - sampling_p) * prev_thought
                        else:
                            auditory_in = tf_aud
                    elif deliberation_mode == "predictive_coding":
                        if t == 0:
                            auditory_in = torch.where(
                                fb_valid_mask[:, 0:1], tf_aud, torch.zeros_like(tf_aud)
                            )
                        else:
                            # Innovation feedback: prev_thought + predictive_gain * (tf_aud - prev_thought)
                            innovation = tf_aud - prev_thought
                            auditory_in = prev_thought + predictive_gain * innovation
                            if self.training:
                                pred_loss_total = pred_loss_total + F.mse_loss(prev_thought, tf_aud.detach())
                    else:
                        if t == 0:
                            auditory_in = torch.where(
                                fb_valid_mask[:, 0:1], sampling_p * tf_aud, torch.zeros_like(tf_aud)
                            )
                        else:
                            auditory_in = sampling_p * tf_aud + (1.0 - sampling_p) * prev_thought
                else:
                    auditory_in = prev_thought if t > 0 else None

                causal_kv = None
                causal_kv_mask = None
                if tf_keys is not None:
                    causal_kv = (tf_keys[:, :, : t + 1, :], tf_values[:, :, : t + 1, :])
                    causal_kv_mask = fb_valid_mask[:, : t + 1] if fb_valid_mask is not None else None

                step_state = state
                if use_core_coupling and auditory_in is not None:
                    coupled_s = state + (0.1 * auditory_in.unsqueeze(1).to(state.dtype) * rad_prof_seq)
                    coupled_s = self._apply_causal_deliberation_probe_step(
                        coupled_s,
                        sensory_kv=sensory_kv,
                        causal_kv=causal_kv,
                        prompt_valid_mask=prompt_valid_mask,
                        causal_kv_mask=causal_kv_mask,
                        step_idx=t,
                    )
                    step_state = self.volumetric_core.deliberate_step(coupled_s)

                step_aff = (
                    per_token_affine[:, t, :]
                    if (per_token_affine is not None and per_token_affine.shape[1] > 1)
                    else (per_token_affine[:, 0, :] if per_token_affine is not None else None)
                )

                if need_hidden:
                    logits, efference, refractory, plan, h_t = self.motor_decoder(
                        state=step_state,
                        sensory_kv=sensory_kv,
                        tied_embedding_weight=tied_w,
                        plan=plan,
                        refractory_trace=refractory,
                        step_idx=t,
                        auditory_feedback=auditory_in,
                        repetition_penalty=rep_penalty,
                        causal_kv=causal_kv,
                        causal_kv_mask=causal_kv_mask,
                        prompt_valid_mask=prompt_valid_mask,
                        return_hidden=True,
                        affine_scale_override=step_aff,
                    )
                    all_h.append(h_t)
                else:
                    logits, efference, refractory, plan = self.motor_decoder(
                        state=step_state,
                        sensory_kv=sensory_kv,
                        tied_embedding_weight=tied_w,
                        plan=plan,
                        refractory_trace=refractory,
                        step_idx=t,
                        auditory_feedback=auditory_in,
                        repetition_penalty=rep_penalty,
                        causal_kv=causal_kv,
                        causal_kv_mask=causal_kv_mask,
                        prompt_valid_mask=prompt_valid_mask,
                        return_hidden=False,
                        affine_scale_override=step_aff,
                    )
                all_logits.append(logits)

                if self.training and pitfall_prob > 0.0 and torch.rand(1).item() < pitfall_prob:
                    # Inject exploratory thought perturbation to force the model to reason and recover from pitfalls
                    logits_in = logits + torch.randn_like(logits) * 1.5
                else:
                    logits_in = logits

                soft_p = F.softmax(logits_in.float(), dim=-1).to(tied_w.dtype)
                soft_emb = soft_p @ tied_w
                soft_emb_diff = 0.2 * soft_emb + 0.8 * soft_emb.detach()
                prev_thought, _ = self.sensory_dnn(soft_emb_diff, pos_offset=prompt_pos_offset + t)

                if getattr(self.config, "use_per_token_efference", False):
                    state = self.volumetric_core.step_efference_fast(state, efference)

            logits_stacked = torch.stack(all_logits, dim=1)
            H = torch.stack(all_h, dim=1) if need_hidden else None

        self.current_spheroid_state = state

        if targets is not None:
            # Pillar 2: Dynamic Answer-Anchor Loss Weighting (AALW) + Selective Loss & Z-Loss parity
            tgt_slice = targets[:, :t_len]
            use_sel = bool(getattr(self.config, "use_selective_loss", False))
            z_w = float(getattr(self.config, "z_loss_weight", 0.0))
            logits_f32 = logits_stacked.float()

            if target_weights is not None or use_anchor_loss or use_sel or z_w > 0.0:
                valid_mask = (tgt_slice >= 0) & (tgt_slice != -100)
                if target_weights is not None:
                    token_weights = target_weights[:, :t_len].to(dev)
                elif use_anchor_loss:
                    is_anchor = (tgt_slice == anchor_token_id)
                    after_anchor = (torch.cumsum(is_anchor.long(), dim=-1) > 0)
                    has_anchor = is_anchor.any(dim=-1, keepdim=True)
                    w = torch.where(has_anchor, torch.where(after_anchor, anchor_weight, 1.0), anchor_weight)
                    token_weights = torch.where(valid_mask, w, torch.zeros_like(w))
                else:
                    token_weights = valid_mask.float()

                loss_2d = F.cross_entropy(
                    logits_f32.view(-1, self.config.vocab_size),
                    tgt_slice.contiguous().view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(B, t_len)
                w_2d = token_weights.float() * valid_mask.float()
                if use_sel:
                    gamma = float(getattr(self.config, "selective_focal_gamma", 0.5))
                    noise_cap = float(getattr(self.config, "selective_noise_cap", 8.5))
                    with torch.no_grad():
                        m_f = valid_mask.float()
                        p_t = torch.exp(-loss_2d.clamp(0.0, 20.0))
                        focal_w = (1.0 - p_t).clamp(min=1e-4).pow(gamma)
                        noise_w = (noise_cap / loss_2d.clamp(min=1e-4)).clamp(max=1.0)
                        sel_w = focal_w * noise_w
                        sel_mean = (sel_w * m_f).sum() / m_f.sum().clamp(min=1.0)
                        sel_w = sel_w / sel_mean.clamp(min=1e-4)
                    loss_2d = loss_2d * sel_w
                if z_w > 0.0:
                    lse_2d = torch.logsumexp(logits_f32, dim=-1)
                    loss_2d = loss_2d + z_w * (lse_2d ** 2)
                seq_weights = torch.clamp(w_2d.sum(dim=-1), min=1e-5)
                seq_losses = (loss_2d * w_2d).sum(dim=-1) / seq_weights
                loss = seq_losses.mean()
            else:
                loss = F.cross_entropy(
                    logits_f32.view(-1, self.config.vocab_size),
                    tgt_slice.contiguous().view(-1),
                    ignore_index=-100,
                )

            # Anti-Premature Tool Unlikelihood Penalty: penalizes tool token if explicitly configured
            if suppress_premature_act and t_len > 0:
                act_id = getattr(self.config, "tool_token_id", None) or getattr(self.config, "act_token_id", None)
                if act_id is not None:
                    non_act_mask = (tgt_slice >= 0) & (tgt_slice != -100) & (tgt_slice != act_id)
                    if non_act_mask.any():
                        log_probs = F.log_softmax(logits_stacked.float(), dim=-1)
                        act_log_prob = log_probs[:, :, act_id]
                        act_prob = torch.exp(act_log_prob)
                        act_unlikelihood = -torch.log(torch.clamp(1.0 - act_prob, min=1e-5))
                        act_penalty = (act_unlikelihood * non_act_mask.float()).sum() / torch.clamp(non_act_mask.float().sum(), min=1.0)
                        loss = loss + act_penalty_weight * act_penalty

            # Auxiliary predictive coding thought alignment loss
            if deliberation_mode == "predictive_coding" and t_len > 1 and pred_loss_total.item() > 0:
                loss = loss + 0.1 * (pred_loss_total / max(1, t_len - 1))

            # Auxiliary Multi-Token Prediction (MTP) loss for future token forecasting
            if has_mtp and H is not None:
                mtp_loss_total = torch.tensor(0.0, device=dev)
                h_curr = H
                temp = float(torch.clamp(self.motor_decoder.temperature_scale, 0.1, 5.0).item())
                tgt_full = targets[:, :t_len]
                num_heads_computed = 0
                for k, mtp_head in enumerate(self.mtp_heads):
                    offset = k + 1
                    if t_len > offset:
                        prev_tok = tgt_full[:, k : t_len - 1]
                        prev_emb = self.sensory_dnn.embedding(torch.clamp(prev_tok, min=0))
                        prev_emb = prev_emb * (prev_tok >= 0).unsqueeze(-1).to(prev_emb.dtype)
                        h_slice = h_curr[:, : t_len - offset, :]
                        mtp_logits, h_next = mtp_head(h_slice, prev_emb, tied_w, temp=temp)
                        tgt_future = tgt_full[:, offset : t_len]
                        mtp_l = F.cross_entropy(
                            mtp_logits.reshape(-1, self.config.vocab_size).float(),
                            tgt_future.contiguous().reshape(-1),
                            ignore_index=-100,
                        )
                        if not torch.isnan(mtp_l):
                            mtp_loss_total = mtp_loss_total + mtp_l
                            num_heads_computed += 1
                        h_curr = h_next
                if num_heads_computed > 0:
                    loss = loss + (0.3 / len(self.mtp_heads)) * mtp_loss_total

            if self.config.use_energy_regularization:
                loss = loss + 0.01 * (energy_loss / max(cycles, 1))
            if use_adapt:
                loss = loss + 0.001 * (halt_loss / max(cycles, 1))

            if return_hidden_states:
                return loss, logits_stacked, H
            return loss, logits_stacked

        if return_hidden_states:
            return logits_stacked, H
        return logits_stacked

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.25,
        thinking_cycles: Optional[int] = None,
        eos_token_id: int = 2,
        seed_token_id: Optional[int] = None,
        stop_token_ids: Optional[Union[Tuple[int, ...], List[int]]] = None,
        persona_id: Optional[Union[int, torch.Tensor]] = None,
        images: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        perceptual_inputs: Optional[torch.Tensor] = None,
        memory_ids: Optional[torch.Tensor] = None,
        memory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        memory_valid_mask: Optional[torch.Tensor] = None,
        memory_keys_pre_rotated: bool = False,
        pad_id: int = 0,
    ) -> torch.Tensor:
        """Closed-loop autoregressive generation with discrete token auditory feedback and optional sensory_kv injection."""
        self.eval()
        B, L = prompt_ids.shape
        dev = prompt_ids.device
        use_adapt = self.config.use_adaptive_thinking and self.halting_gate is not None
        cycles = thinking_cycles if thinking_cycles is not None else (self.config.max_thinking_cycles if use_adapt else self.config.thinking_cycles)

        # 0. Optional Pillar 2 sensory_kv Memory Prefix (positions 0 .. L_mem - 1)
        mem_kv, mem_valid_mask, L_mem = self._prepare_sensory_memory_prefix(
            batch_size=B,
            device=dev,
            pad_id=pad_id,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
        )

        # 1. Sensory Ingestion (Multimodal Images, Audio, Perceptual Flux or Text)
        sensory_tokens_list = []
        if images is not None and self.image_stem is not None:
            sensory_tokens_list.append(self.image_stem(images))
        if audio is not None and self.audio_stem is not None:
            sensory_tokens_list.append(self.audio_stem(audio))
        if perceptual_inputs is not None:
            sensory_tokens_list.append(perceptual_inputs)

        has_perceptual = len(sensory_tokens_list) > 0 and self.perceptual_projector is not None
        if has_perceptual:
            raw_p_flux = torch.cat(sensory_tokens_list, dim=1)  # [B, P_total, visual_dim]
            B_vis, P_vis, _ = raw_p_flux.shape
            vis_flux = self.perceptual_projector(raw_p_flux)   # [B, P_total, surface_dim]
            if prompt_ids.dim() == 2 and prompt_ids.dtype in (torch.int32, torch.int64):
                txt_emb = self.sensory_dnn.embedding(prompt_ids)  # [B, L, D]
                combined_emb = torch.cat([vis_flux, txt_emb], dim=1)  # [B, P+L, D]
                sensory_flux, sensory_kv = self.sensory_dnn(combined_emb, pos_offset=L_mem)
                vis_mask = torch.ones(B_vis, P_vis, device=dev)
                txt_mask = (prompt_ids != pad_id).float()
                combined_mask = torch.cat([vis_mask, txt_mask], dim=1)
                prompt_valid_mask = combined_mask.bool()
                prompt_centroid = self._recency_weighted_pool(sensory_flux, combined_mask)
            else:
                combined_emb = torch.cat([vis_flux, prompt_ids], dim=1)
                sensory_flux, sensory_kv = self.sensory_dnn(combined_emb, pos_offset=L_mem)
                prompt_valid_mask = torch.ones((B_vis, combined_emb.shape[1]), dtype=torch.bool, device=dev) if L_mem > 0 else None
                prompt_centroid = self._recency_weighted_pool(sensory_flux)
            B = B_vis
        else:
            prompt_mask_b = prompt_ids != pad_id
            prompt_mask = prompt_mask_b.float()
            safe_mask = torch.where(prompt_mask.sum(dim=1, keepdim=True) > 0, prompt_mask, torch.ones_like(prompt_mask))
            prompt_valid_mask = safe_mask.bool()
            prompt_attn_mask = prompt_valid_mask.unsqueeze(1).unsqueeze(2)
            sensory_flux, sensory_kv = self.sensory_dnn(prompt_ids, pos_offset=L_mem, attn_mask=prompt_attn_mask)
            prompt_centroid = self._recency_weighted_pool(sensory_flux, safe_mask)

        use_rope_gen = bool(self.motor_decoder.use_rope)
        delib_keys_pre_rotated = False
        if mem_kv is not None and L_mem > 0:
            if memory_keys_pre_rotated and use_rope_gen:
                prompt_k_rot = apply_rope(
                    sensory_kv[0],
                    self.motor_decoder.rope_cos,
                    self.motor_decoder.rope_sin,
                    offset=L_mem,
                    theta=self.motor_decoder.rope_theta,
                )
                sensory_kv = (
                    torch.cat([mem_kv[0].to(prompt_k_rot.dtype), prompt_k_rot], dim=2),
                    torch.cat([mem_kv[1].to(sensory_kv[1].dtype), sensory_kv[1]], dim=2),
                )
                delib_keys_pre_rotated = True
            else:
                sensory_kv = (
                    torch.cat([mem_kv[0].to(sensory_kv[0].dtype), sensory_kv[0]], dim=2),
                    torch.cat([mem_kv[1].to(sensory_kv[1].dtype), sensory_kv[1]], dim=2),
                )
            if prompt_valid_mask is None:
                prompt_valid_mask = torch.ones((B, sensory_kv[0].shape[2] - L_mem), dtype=torch.bool, device=dev)
            prompt_valid_mask = torch.cat([mem_valid_mask, prompt_valid_mask], dim=1)

        # 2. State Initialization: Radial laminar depth profile ensuring all shells receive signal
        radial_profile = self._compute_radial_profile(dev, dtype=torch.float32)
        state = (prompt_centroid.unsqueeze(1).repeat(1, self.config.num_shells, 1).float() * radial_profile).to(prompt_centroid.dtype)

        use_contract = getattr(self.config, "use_contractive_deliberation", True)
        delib_decay = getattr(self.config, "contractive_delib_decay", 0.75)
        init_scale = state.norm(p=2, dim=-1, keepdim=True) + 1e-8
        target_scale = init_scale if getattr(self.config, "preserve_shell_norm_clamp", True) else init_scale.mean(dim=1, keepdim=True)

        prev_delta = None
        for cycle in range(cycles):
            state = self._apply_deliberation_probe(state, sensory_kv, cycle, keys_pre_rotated=delib_keys_pre_rotated)

            raw_next = self.volumetric_core.deliberate_step(state)
            if use_contract:
                alpha = float(delib_decay ** cycle)
                updated = state + alpha * (raw_next - state)
                norm_up = updated.norm(p=2, dim=-1, keepdim=True) + 1e-8
                next_state = (updated / norm_up) * target_scale
            else:
                next_state = raw_next

            if use_adapt:
                core_state = next_state[:, 0, :] if getattr(self.config, "use_core_halting", True) else next_state.mean(dim=1)
                halt_prob = torch.sigmoid(self.halting_gate(core_state))
                if (halt_prob > self.config.thinking_halt_threshold).all():
                    state = next_state
                    break

            if use_contract:
                should_halt, prev_delta = self._check_deliberation_early_halt(state, next_state, init_scale, prev_delta, cycle)
                if should_halt:
                    state = next_state
                    break

            state = next_state

        # 3. Motor generation loop
        plan = self.motor_decoder.init_plan(B, dev, persona_id=persona_id) if self.config.use_plan else None
        refractory = torch.zeros(B, self.config.vocab_size, device=dev, dtype=state.dtype)
        prev_thought = torch.zeros(B, self.config.surface_dim, device=dev, dtype=state.dtype)

        generated_tokens = []
        causal_keys_list = []
        causal_values_list = []
        causal_mask_list = []

        L_prompt = sensory_kv[0].shape[2] if sensory_kv is not None else L
        if prompt_valid_mask is not None:
            p_pos_idx = torch.arange(prompt_valid_mask.shape[1], device=dev, dtype=torch.long).unsqueeze(0)
            last_vp = torch.where(prompt_valid_mask, p_pos_idx, torch.zeros_like(p_pos_idx)).max(dim=1).values
            prompt_pos_offset = torch.where(prompt_valid_mask.any(dim=1), last_vp + 1, torch.zeros_like(last_vp))
        else:
            prompt_pos_offset = L_prompt

        # Prepend silence/BOS slot 0 to match teacher-forcing layout (masked out from attention)
        dummy_pad = torch.zeros((B, 1), dtype=torch.long, device=dev)
        _, (sil_k, sil_v) = self.sensory_dnn(dummy_pad, pos_offset=prompt_pos_offset, is_causal=True)
        if delib_keys_pre_rotated:
            sil_k = apply_rope(
                sil_k,
                self.motor_decoder.rope_cos,
                self.motor_decoder.rope_sin,
                offset=L_prompt,
                theta=self.motor_decoder.rope_theta,
            )
        causal_keys_list.append(sil_k)
        causal_values_list.append(sil_v)
        causal_mask_list.append(torch.zeros((B, 1), dtype=torch.bool, device=dev))

        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        tied_w = self.sensory_dnn.embedding.weight
        fb_history: Optional[torch.Tensor] = None
        use_core_coupling = bool(getattr(self.config, "use_sensory_core_coupling", False))
        rad_prof_gen = radial_profile.to(state.dtype)

        th_start = getattr(self.config, "think_token_id", None) or 29
        th_end = getattr(self.config, "think_end_token_id", None) or 30
        act_start = getattr(self.config, "tool_token_id", None) or getattr(self.config, "act_token_id", None) or 31
        act_end = getattr(self.config, "tool_end_token_id", None) or getattr(self.config, "act_end_token_id", None) or 32
        if prompt_ids.dim() == 2 and prompt_ids.dtype in (torch.int32, torch.int64):
            mode_th = (prompt_ids == th_start).sum(dim=-1) > (prompt_ids == th_end).sum(dim=-1)
            mode_ac = (prompt_ids == act_start).sum(dim=-1) > (prompt_ids == act_end).sum(dim=-1)
        else:
            mode_th = torch.zeros((B,), dtype=torch.bool, device=dev)
            mode_ac = torch.zeros((B,), dtype=torch.bool, device=dev)
        has_tri_aff = (
            self.motor_decoder.use_tied_embeddings
            and self.motor_decoder.affine_scale is not None
            and self.motor_decoder.affine_think is not None
            and self.motor_decoder.affine_act is not None
            and self.motor_decoder.affine_answer is not None
        )

        stop_ids = tuple(
            int(s)
            for s in (stop_token_ids if stop_token_ids is not None else (eos_token_id,))
            if s is not None
        )
        for t in range(max_new_tokens):
            auditory_in = prev_thought if t > 0 else None

            # Causal KV Cache: Query past emitted tokens
            causal_kv = (torch.cat(causal_keys_list, dim=2), torch.cat(causal_values_list, dim=2))
            causal_kv_mask = torch.cat(causal_mask_list, dim=1)

            step_state = state
            if use_core_coupling and auditory_in is not None:
                coupled_s = state + (0.1 * auditory_in.unsqueeze(1).to(state.dtype) * rad_prof_gen)
                coupled_s = self._apply_causal_deliberation_probe_step(
                    coupled_s,
                    sensory_kv=sensory_kv,
                    causal_kv=causal_kv,
                    prompt_valid_mask=prompt_valid_mask,
                    causal_kv_mask=causal_kv_mask,
                    step_idx=t,
                    keys_pre_rotated=delib_keys_pre_rotated,
                )
                step_state = self.volumetric_core.deliberate_step(coupled_s)

            step_aff = None
            if has_tri_aff:
                head_mod = torch.where(
                    mode_th.unsqueeze(-1),
                    self.motor_decoder.affine_think.to(state.dtype).unsqueeze(0),
                    torch.where(
                        mode_ac.unsqueeze(-1),
                        self.motor_decoder.affine_act.to(state.dtype).unsqueeze(0),
                        self.motor_decoder.affine_answer.to(state.dtype).unsqueeze(0),
                    ),
                )
                step_aff = self.motor_decoder.affine_scale.to(state.dtype).unsqueeze(0) * head_mod

            logits, efference, refractory, plan = self.motor_decoder(
                state=step_state,
                sensory_kv=sensory_kv,
                tied_embedding_weight=tied_w,
                plan=plan,
                refractory_trace=refractory,
                step_idx=t,
                auditory_feedback=auditory_in,
                repetition_penalty=repetition_penalty,
                causal_kv=causal_kv,
                causal_kv_mask=causal_kv_mask,
                prompt_valid_mask=prompt_valid_mask,
                affine_scale_override=step_aff,
                keys_pre_rotated=delib_keys_pre_rotated,
            )

            if t == 0 and seed_token_id is not None:
                next_tok = torch.full((B, 1), int(seed_token_id), dtype=torch.long, device=dev)
            else:
                # Temperature and sampling
                logits = logits / max(temperature, 1e-4)

                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")

                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cum_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = False
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float("Inf")

                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)  # [B, 1]

            generated_tokens.append(next_tok)
            flat_tok = next_tok.squeeze(-1)

            # Thought re-afference with full causal sensory self-attention + extra_layers (exact JAX parity)
            tok_col = flat_tok.unsqueeze(1)
            fb_history = tok_col if fb_history is None else torch.cat([fb_history, tok_col], dim=1)
            prev_thought_seq, (tok_k_all, tok_v_all) = self.sensory_dnn(
                fb_history, pos_offset=prompt_pos_offset + 1, is_causal=True
            )
            prev_thought = prev_thought_seq[:, -1, :]
            step_k = tok_k_all[:, :, -1:, :]
            if delib_keys_pre_rotated:
                step_k = apply_rope(
                    step_k,
                    self.motor_decoder.rope_cos,
                    self.motor_decoder.rope_sin,
                    offset=L_prompt + 1 + t,
                    theta=self.motor_decoder.rope_theta,
                )
            causal_keys_list.append(step_k)
            causal_values_list.append(tok_v_all[:, :, -1:, :])
            causal_mask_list.append(torch.ones((B, 1), dtype=torch.bool, device=dev))

            mode_th = (mode_th | (flat_tok == th_start)) & (flat_tok != th_end)
            mode_ac = (mode_ac | (flat_tok == act_start)) & (flat_tok != act_end)

            for sid in stop_ids:
                finished = finished | (flat_tok == sid)
            if finished.all():
                break

            # Lightweight O(1) bounded efference copy propagation (if enabled)
            if getattr(self.config, "use_per_token_efference", False):
                state = self.volumetric_core.step_efference_fast(state, efference)

        self.current_spheroid_state = state
        final_causal_k = torch.cat(causal_keys_list, dim=2)
        final_causal_v = torch.cat(causal_values_list, dim=2)
        final_causal_mask = torch.cat(causal_mask_list, dim=1)
        self.current_causal_kv = (final_causal_k, final_causal_v)
        self.current_causal_mask = final_causal_mask
        if sensory_kv is not None:
            self.current_sensory_kv = (
                torch.cat([sensory_kv[0], final_causal_k], dim=2),
                torch.cat([sensory_kv[1], final_causal_v], dim=2),
            )
        else:
            self.current_sensory_kv = self.current_causal_kv
        return torch.cat(generated_tokens, dim=1)

    @torch.no_grad()
    def generate_causal_prefill(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.3,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        thinking_cycles: Optional[int] = None,
        eos_token_id: int = 2,
        stop_token_ids: Optional[Union[Tuple[int, ...], List[int]]] = None,
        persona_id: Optional[Union[int, torch.Tensor]] = None,
        memory_ids: Optional[torch.Tensor] = None,
        memory_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        memory_valid_mask: Optional[torch.Tensor] = None,
        memory_keys_pre_rotated: bool = False,
        kv_buckets: Optional[Tuple[int, ...]] = KV_CACHE_BUCKETS,
        pad_id: int = 0,
    ) -> torch.Tensor:
        """
        Vectorized parallel causal prefill + static-buffer O(T) decode with 1:1 JAX parity:
          1. Pre-allocates static Arcuate motor KV (`[B, H, total_len, head_dim]`) and
             `num_sensory_layers` sensory KV buffers (`[L_sens, B, H, sens_total_len, head_dim]`)
             with zero per-step `torch.cat` allocations.
          2. Prefills the entire prompt `[B, L]` in ONE parallel causal `sensory_dnn` pass
             (populating BOS at slot 0 + all sensory layers + pre-rotated Arcuate keys).
          3. Supports pre-packed / pre-rotated Pillar 2 `memory_kv` prefixes
             (`memory_keys_pre_rotated=True`) copied straight into `[:L_mem]`.
          4. Decodes `max_new_tokens` steps using O(1) pre-rotated Arcuate KV views and O(T)
             single-token `sensory_dnn.forward_cached_step` updates.
        """
        self.eval()
        B, L = prompt_ids.shape
        dev = prompt_ids.device
        dtype = self.sensory_dnn.embedding.weight.dtype
        num_heads = self.sensory_dnn.num_heads
        head_dim = self.sensory_dnn.head_dim
        num_sens_layers = max(1, int(getattr(self.config, "num_sensory_layers", 1)))
        use_rope_gen = bool(self.motor_decoder.use_rope)
        use_sync_cascade = bool(getattr(self.config, "use_sync_inward_cascade", False))
        use_adapt = (not use_sync_cascade) and self.config.use_adaptive_thinking and self.halting_gate is not None
        cycles = thinking_cycles if thinking_cycles is not None else (
            self.config.thinking_cycles if use_sync_cascade else (self.config.max_thinking_cycles if use_adapt else self.config.thinking_cycles)
        )

        # 0. Optional Pillar 2 sensory_kv Memory Prefix (positions 0 .. L_mem - 1)
        mem_kv, mem_valid_mask, L_mem = self._prepare_sensory_memory_prefix(
            batch_size=B,
            device=dev,
            pad_id=pad_id,
            memory_ids=memory_ids,
            memory_kv=memory_kv,
            memory_valid_mask=memory_valid_mask,
        )

        raw_sens_len = L + max_new_tokens
        raw_total_len = L_mem + L + max_new_tokens
        sens_total_len = _select_static_bucket(raw_sens_len, kv_buckets)
        total_len = _select_static_bucket(raw_total_len, kv_buckets)

        # Static pre-allocated sensory & Arcuate KV buffers (zero torch.cat during decode)
        sens_k_buf = torch.zeros((num_sens_layers, B, num_heads, sens_total_len, head_dim), dtype=dtype, device=dev)
        sens_v_buf = torch.zeros((num_sens_layers, B, num_heads, sens_total_len, head_dim), dtype=dtype, device=dev)
        k_buf = torch.zeros((B, num_heads, total_len, head_dim), dtype=dtype, device=dev)
        v_buf = torch.zeros((B, num_heads, total_len, head_dim), dtype=dtype, device=dev)
        valid_buf = torch.zeros((B, total_len), dtype=torch.bool, device=dev)

        # 1. Parallel causal sensory prefill for the ENTIRE prompt [B, L] (including BOS at slot 0)
        prompt_flux, (prompt_k, prompt_v), (sens_k_pre, sens_v_pre) = self.sensory_dnn(
            prompt_ids,
            pos_offset=L_mem,
            is_causal=True,
            return_layer_kv=True,
        )
        sens_k_buf[:, :, :, :L, :] = sens_k_pre.to(dtype)
        sens_v_buf[:, :, :, :L, :] = sens_v_pre.to(dtype)

        # 2. Populate static Arcuate motor KV buffers with pre-rotated keys
        if mem_kv is not None and L_mem > 0:
            if memory_keys_pre_rotated or not use_rope_gen:
                mk_rot = mem_kv[0]
            else:
                mk_rot = apply_rope(
                    mem_kv[0],
                    self.motor_decoder.rope_cos,
                    self.motor_decoder.rope_sin,
                    offset=0,
                    theta=self.motor_decoder.rope_theta,
                )
            k_buf[:, :, :L_mem, :] = mk_rot.to(dtype)
            v_buf[:, :, :L_mem, :] = mem_kv[1].to(dtype)
            valid_buf[:, :L_mem] = mem_valid_mask

        if use_rope_gen:
            prompt_k_rot = apply_rope(
                prompt_k,
                self.motor_decoder.rope_cos,
                self.motor_decoder.rope_sin,
                offset=L_mem,
                theta=self.motor_decoder.rope_theta,
            )
        else:
            prompt_k_rot = prompt_k
        k_buf[:, :, L_mem : L_mem + L, :] = prompt_k_rot.to(dtype)
        v_buf[:, :, L_mem : L_mem + L, :] = prompt_v.to(dtype)
        valid_buf[:, L_mem : L_mem + L] = True

        # 3. BOS subconscious deliberation on pre-rotated [0 .. L_mem] slice (no double-RoPE)
        delib_kv = (k_buf[:, :, : L_mem + 1, :], v_buf[:, :, : L_mem + 1, :])
        prompt_centroid = prompt_flux[:, 0, :]
        radial_profile = self._compute_radial_profile(dev, dtype=torch.float32)
        state = (prompt_centroid.unsqueeze(1).repeat(1, self.config.num_shells, 1).float() * radial_profile).to(prompt_centroid.dtype)

        use_contract = (not use_sync_cascade) and getattr(self.config, "use_contractive_deliberation", True)
        delib_decay = getattr(self.config, "contractive_delib_decay", 0.75)
        init_scale = state.norm(p=2, dim=-1, keepdim=True) + 1e-8
        target_scale = init_scale if getattr(self.config, "preserve_shell_norm_clamp", True) else init_scale.mean(dim=1, keepdim=True)
        prev_delta = None
        for cycle in range(cycles):
            state = self._apply_deliberation_probe(state, delib_kv, cycle, keys_pre_rotated=use_rope_gen)
            raw_next = self.volumetric_core.deliberate_step(state)
            if use_contract:
                alpha = float(delib_decay ** cycle)
                updated = state + alpha * (raw_next - state)
                norm_up = updated.norm(p=2, dim=-1, keepdim=True) + 1e-8
                next_state = (updated / norm_up) * target_scale
            else:
                next_state = raw_next
            if use_adapt:
                core_state = next_state[:, 0, :] if getattr(self.config, "use_core_halting", True) else next_state.mean(dim=1)
                if (torch.sigmoid(self.halting_gate(core_state)) > self.config.thinking_halt_threshold).all():
                    state = next_state
                    break
            if use_contract:
                should_halt, prev_delta = self._check_deliberation_early_halt(state, next_state, init_scale, prev_delta, cycle)
                if should_halt:
                    state = next_state
                    break
            state = next_state

        plan = self.motor_decoder.init_plan(B, dev, persona_id=persona_id) if self.config.use_plan else None
        refractory = torch.zeros(B, self.config.vocab_size, device=dev, dtype=state.dtype)
        tied_w = self.sensory_dnn.embedding.weight
        th_start = getattr(self.config, "think_token_id", None) or 29
        th_end = getattr(self.config, "think_end_token_id", None) or 30
        act_start = getattr(self.config, "tool_token_id", None) or getattr(self.config, "act_token_id", None) or 31
        act_end = getattr(self.config, "tool_end_token_id", None) or getattr(self.config, "act_end_token_id", None) or 32
        bos_flat = prompt_ids[:, 0]
        mode_th = (bos_flat == th_start) & (bos_flat != th_end)
        mode_ac = (bos_flat == act_start) & (bos_flat != act_end)
        has_tri_aff = (
            self.motor_decoder.use_tied_embeddings
            and self.motor_decoder.affine_scale is not None
            and self.motor_decoder.affine_think is not None
            and self.motor_decoder.affine_act is not None
            and self.motor_decoder.affine_answer is not None
        )
        stop_ids = tuple(int(s) for s in (stop_token_ids if stop_token_ids is not None else (eos_token_id,)) if s is not None)
        finished = torch.zeros(B, dtype=torch.bool, device=dev)
        use_core_coupling = bool(getattr(self.config, "use_sensory_core_coupling", False))
        use_per_tok_eff = bool(getattr(self.config, "use_per_token_efference", False))
        rad_prof_cpl = radial_profile.to(state.dtype)

        def _compute_step_affine() -> Optional[torch.Tensor]:
            if not has_tri_aff:
                return None
            head_mod = torch.where(
                mode_th.unsqueeze(-1),
                self.motor_decoder.affine_think.to(state.dtype).unsqueeze(0),
                torch.where(
                    mode_ac.unsqueeze(-1),
                    self.motor_decoder.affine_act.to(state.dtype).unsqueeze(0),
                    self.motor_decoder.affine_answer.to(state.dtype).unsqueeze(0),
                ),
            )
            return self.motor_decoder.affine_scale.to(state.dtype).unsqueeze(0) * head_mod

        # 4. Motor-state prefill warmup (t = 0 .. L - 2): zero sensory calls, zero torch.cat
        for t in range(max(0, L - 1)):
            active_kv_len = L_mem + t + 1
            kv_view = (k_buf[:, :, :active_kv_len, :], v_buf[:, :, :active_kv_len, :])
            mask_view = valid_buf[:, :active_kv_len]
            feed_in = prompt_flux[:, t, :] if t > 0 else None

            step_state = state
            if use_core_coupling:
                fb_vec = feed_in if feed_in is not None else torch.zeros_like(state[:, 0, :])
                coupled_s = state + (0.1 * fb_vec.unsqueeze(1).to(state.dtype) * rad_prof_cpl)
                coupled_s = self._apply_causal_deliberation_probe_step(
                    coupled_s,
                    sensory_kv=kv_view,
                    prompt_valid_mask=mask_view,
                    step_idx=t,
                    keys_pre_rotated=use_rope_gen,
                    query_position=L_mem + t + 1,
                )
                step_state = self.volumetric_core.deliberate_step(coupled_s)

            _, efference, refractory, plan = self.motor_decoder(
                state=step_state,
                sensory_kv=kv_view,
                tied_embedding_weight=tied_w,
                plan=plan,
                refractory_trace=refractory,
                step_idx=t,
                auditory_feedback=feed_in,
                repetition_penalty=repetition_penalty,
                prompt_valid_mask=mask_view,
                affine_scale_override=_compute_step_affine(),
                keys_pre_rotated=use_rope_gen,
                query_position=L_mem + t + 1,
            )

            nxt_p_tok = prompt_ids[:, t + 1]
            mode_th = (mode_th | (nxt_p_tok == th_start)) & (nxt_p_tok != th_end)
            mode_ac = (mode_ac | (nxt_p_tok == act_start)) & (nxt_p_tok != act_end)
            if use_per_tok_eff:
                state = self.volumetric_core.step_efference_fast(state, efference)

        if max_new_tokens <= 0:
            return torch.empty((B, 0), dtype=torch.long, device=dev)

        # 5. Pre-allocated O(T) decode loop (ONLY max_new_tokens steps, zero torch.cat)
        prev_thought: Optional[torch.Tensor] = prompt_flux[:, L - 1, :] if L > 1 else None
        generated_tokens: List[torch.Tensor] = []

        for step_idx in range(max_new_tokens):
            t = (L - 1) + step_idx
            active_kv_len = L_mem + t + 1
            kv_view = (k_buf[:, :, :active_kv_len, :], v_buf[:, :, :active_kv_len, :])
            mask_view = valid_buf[:, :active_kv_len]
            feed_in = prev_thought if (prev_thought is not None and t > 0) else None

            step_state = state
            if use_core_coupling:
                fb_vec = feed_in if feed_in is not None else torch.zeros_like(state[:, 0, :])
                coupled_s = state + (0.1 * fb_vec.unsqueeze(1).to(state.dtype) * rad_prof_cpl)
                coupled_s = self._apply_causal_deliberation_probe_step(
                    coupled_s,
                    sensory_kv=kv_view,
                    prompt_valid_mask=mask_view,
                    step_idx=t,
                    keys_pre_rotated=use_rope_gen,
                    query_position=L_mem + t + 1,
                )
                step_state = self.volumetric_core.deliberate_step(coupled_s)

            logits, efference, refractory, plan = self.motor_decoder(
                state=step_state,
                sensory_kv=kv_view,
                tied_embedding_weight=tied_w,
                plan=plan,
                refractory_trace=refractory,
                step_idx=t,
                auditory_feedback=feed_in,
                repetition_penalty=repetition_penalty,
                prompt_valid_mask=mask_view,
                affine_scale_override=_compute_step_affine(),
                keys_pre_rotated=use_rope_gen,
                query_position=L_mem + t + 1,
            )

            if temperature <= 1e-4:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                scaled = logits / float(temperature)
                if top_k > 0:
                    v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled[scaled < v[:, [-1]]] = -float("Inf")
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    to_remove = cum_probs > top_p
                    to_remove[:, 1:] = to_remove[:, :-1].clone()
                    to_remove[:, 0] = False
                    scaled[to_remove.scatter(1, sorted_indices, to_remove)] = -float("Inf")
                next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)

            generated_tokens.append(next_tok)
            flat_tok = next_tok.squeeze(-1)
            for sid in stop_ids:
                finished = finished | (flat_tok == sid)
            if finished.all() or step_idx == max_new_tokens - 1:
                break

            s_slot = L + step_idx
            kv_slot = L_mem + L + step_idx
            tok_flux, (tk, tv) = self.sensory_dnn.forward_cached_step(
                next_tok,
                pos_offset=kv_slot,
                sens_k_buf=sens_k_buf,
                sens_v_buf=sens_v_buf,
                cache_slot=s_slot,
            )
            prev_thought = tok_flux[:, 0, :]
            if use_rope_gen:
                tk_rot = apply_rope(
                    tk,
                    self.motor_decoder.rope_cos,
                    self.motor_decoder.rope_sin,
                    offset=kv_slot,
                    theta=self.motor_decoder.rope_theta,
                )
            else:
                tk_rot = tk
            k_buf[:, :, kv_slot : kv_slot + 1, :] = tk_rot.to(dtype)
            v_buf[:, :, kv_slot : kv_slot + 1, :] = tv.to(dtype)
            valid_buf[:, kv_slot] = True

            mode_th = (mode_th | (flat_tok == th_start)) & (flat_tok != th_end)
            mode_ac = (mode_ac | (flat_tok == act_start)) & (flat_tok != act_end)
            if use_per_tok_eff:
                state = self.volumetric_core.step_efference_fast(state, efference)

        if not generated_tokens:
            return torch.empty((B, 0), dtype=torch.long, device=dev)
        return torch.cat(generated_tokens, dim=1)

    @torch.no_grad()
    def draft_speculative_tokens(
        self,
        h_last: torch.Tensor,
        last_token_id: torch.Tensor,
        num_tokens: Optional[int] = None,
    ) -> List[torch.Tensor]:
        """
        Drafts speculative future tokens using trained MTP heads in O(1) latency.
        Args:
            h_last: Motor hidden representation [B, surface_dim] or [B, 1, surface_dim]
            last_token_id: Emitted token ID [B] or [B, 1]
            num_tokens: Maximum number of tokens to draft (defaults to all available MTP heads)
        Returns:
            draft_tokens: List of drafted token tensors each [B]
        """
        if len(self.mtp_heads) == 0:
            return []

        max_draft = len(self.mtp_heads) if num_tokens is None else min(num_tokens, len(self.mtp_heads))
        if max_draft <= 0:
            return []

        if last_token_id.dim() == 1:
            tok = last_token_id
        else:
            tok = last_token_id.squeeze(-1)

        h_curr = h_last.unsqueeze(1) if h_last.dim() == 2 else h_last  # [B, 1, D]
        draft_tokens = []
        tied_w = self.sensory_dnn.embedding.weight
        temp = float(torch.clamp(self.motor_decoder.temperature_scale, 0.1, 5.0).item())

        for k in range(max_draft):
            prev_emb = self.sensory_dnn.embedding(torch.clamp(tok, min=0)).unsqueeze(1)  # [B, 1, D]
            logits_k, h_next = self.mtp_heads[k](h_curr, prev_emb, tied_w, temp=temp)
            tok = torch.argmax(logits_k.squeeze(1), dim=-1)  # [B]
            draft_tokens.append(tok)
            h_curr = h_next

        return draft_tokens

    def generate_text(
        self,
        prompt: str,
        tokenizer: Any,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.25,
        thinking_cycles: Optional[int] = None,
        device: Optional[torch.device] = None,
        strict_act: bool = False,
        seed_token_id: Optional[int] = None,
        return_parsed: bool = False,
        images: Optional[torch.Tensor] = None,
        audio: Optional[torch.Tensor] = None,
        perceptual_inputs: Optional[torch.Tensor] = None,
        execute_tools: bool = True,
        raw_prompt: bool = False,
    ) -> Union[str, Dict[str, Any]]:
        """
        Generates text using the 3-tier cognitive output protocol:
          1. Thinking   : <think> ... </think> -> Private scratchpad (hidden or collapsed)
          2. Talking    : Unbounded plain text to EOS -> Fluid zero-overhead answering
          3. Tool Action: <tool_call> ... </tool_call> -> Structured external tool execution boundary
        """
        from src.corpus import (
            format_stimulus_prompt,
            clean_motor_response,
            encode_no_special,
            get_bio_token_ids,
            extract_strict_act_payload,
            parse_model_output,
        )

        dev = device if device is not None else next(self.parameters()).device
        bio_ids = get_bio_token_ids(tokenizer)
        raw_eos = getattr(tokenizer, "eos_token_id", 2)
        eos_id = int(raw_eos) if raw_eos is not None else 2
        seed_id = seed_token_id  # Unbiased generation: do not force tool call by default

        # Dynamic Stopping Criteria: EOS, ChatML <|im_end|> (when ChatML is used), and optional end delimiters
        stop_list = [eos_id]
        if "<|im_start|>" in prompt or "<|im_end|>" in prompt:
            im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else 28
            if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id != getattr(tokenizer, "unk_token_id", 0):
                stop_list.append(im_end_id)
            else:
                stop_list.append(28)
        if strict_act and (bio_ids.get("tool_call_end") is not None or bio_ids.get("act_end") is not None):
            end_t = bio_ids.get("tool_call_end") or bio_ids.get("act_end")
            stop_list.append(end_t)

        stop_ids = tuple(s for s in stop_list if s is not None)

        if raw_prompt and images is None and audio is None and perceptual_inputs is None:
            raw_ids = tokenizer(prompt, add_special_tokens=True).input_ids
            input_ids = [t % self.config.vocab_size for t in raw_ids] or [getattr(tokenizer, "bos_token_id", 1) or 1]
            tok_tensor = torch.tensor([input_ids], dtype=torch.long, device=dev)
            out_ids = self.generate_causal_prefill(
                tok_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                thinking_cycles=thinking_cycles,
                eos_token_id=eos_id,
                stop_token_ids=stop_ids,
            )
        else:
            formatted_prompt = format_stimulus_prompt(prompt)
            raw_ids = encode_no_special(tokenizer, formatted_prompt)
            input_ids = [t % self.config.vocab_size for t in raw_ids] or [getattr(tokenizer, "bos_token_id", 1) or 1]
            tok_tensor = torch.tensor([input_ids], dtype=torch.long, device=dev)
            out_ids = self.generate(
                tok_tensor,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                thinking_cycles=thinking_cycles,
                eos_token_id=eos_id,
                seed_token_id=seed_id,
                stop_token_ids=stop_ids,
                images=images,
                audio=audio,
                perceptual_inputs=perceptual_inputs,
            )
        seq = out_ids[0].tolist()

        if strict_act:
            return extract_strict_act_payload(seq, tokenizer)

        for idx_tok, tid in enumerate(seq):
            if tid in stop_ids and (seed_id is None or tid != seed_id):
                seq = seq[:idx_tok]
                break

        decoded = tokenizer.decode(seq, skip_special_tokens=False)
        # Check text-level stops: ChatML <|im_end|>, </s>
        for stop_str in ("<|im_end|>", "</s>"):
            if stop_str in decoded:
                decoded = decoded.split(stop_str)[0]

        parsed = parse_model_output(decoded)
        if execute_tools and parsed.get("tool_calls"):
            try:
                from src.agentic_harness import execute_agentic_tool
                primary_call = parsed["tool_calls"][0]
                tool_res = execute_agentic_tool(primary_call)
                if tool_res is not None:
                    parsed["tool_result"] = tool_res
                    if not parsed.get("answer"):
                        parsed["answer"] = tool_res
            except Exception:
                pass

        if return_parsed:
            return parsed

        if parsed.get("answer"):
            return parsed["answer"]
        if parsed.get("tool_calls"):
            return parsed["tool_calls"][0]
        if parsed.get("thinking"):
            return parsed["thinking"]
        return clean_motor_response(decoded)

    @torch.no_grad()
    def generate_with_agentic_loop(
        self,
        prompt: str,
        tokenizer: Any,
        max_new_tokens: int = 64,
        temperature: float = 0.1,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Executes a 2-turn closed-loop agentic ReAct rollout:
        Turn 1: Model emits deliberate action (<tool_call> calc(...) </tool_call>).
        Execution: Safe deterministic tool execution in sandbox.
        Turn 2: Tool observation is fed back to produce final verified answer.
        """
        from src.agentic_harness import execute_agentic_tool

        dev = device if device is not None else next(self.parameters()).device
        step1 = self.generate_text(
            prompt=prompt,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            device=dev,
            return_parsed=True,
            execute_tools=True,
        )
        tool_calls = step1.get("tool_calls", [])
        if not tool_calls:
            return {
                "prompt": prompt,
                "thinking": step1.get("thinking", ""),
                "tool_call": None,
                "tool_result": None,
                "answer": step1.get("answer", ""),
            }

        tool_call = tool_calls[0]
        tool_res = step1.get("tool_result") or execute_agentic_tool(tool_call)

        # Closed-loop stimulus continuation
        feedback_prompt = f"{prompt.strip()}\n<tool_call> {tool_call} </tool_call>\n<tool_response> {tool_res} </tool_response>\nAnswer:"
        step2 = self.generate_text(
            prompt=feedback_prompt,
            tokenizer=tokenizer,
            max_new_tokens=32,
            temperature=0.1,
            device=dev,
            return_parsed=False,
            execute_tools=False,
        )
        final_answer = step2.strip()
        if not final_answer or len(final_answer) < 1:
            final_answer = tool_res

        return {
            "prompt": prompt,
            "thinking": step1.get("thinking", ""),
            "tool_call": tool_call,
            "tool_result": tool_res,
            "answer": final_answer,
        }

    @torch.no_grad()
    def generate_tri_stream(
        self,
        prompt: str,
        tokenizer: Any,
        max_new_tokens: int = 128,
        temperature: float = 0.6,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        device: Optional[torch.device] = None,
        phased: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, str]:
        """
        Simultaneous Tri-Head Cognitive Emission:
        Emits all 3 streams simultaneously from the shared manifold hidden state:
          - Head 1 (Think)  : Emits cognitive reasoning scratchpad (<think>)
          - Head 2 (Act)    : Emits tool actions (<tool_call>)
          - Head 3 (Answer) : Emits natural conversational answer (Plain Text)
        """
        from src.corpus import format_stimulus_prompt, encode_no_special

        dev = device if device is not None else next(self.parameters()).device
        formatted_prompt = format_stimulus_prompt(prompt)
        raw_ids = encode_no_special(tokenizer, formatted_prompt)
        input_ids = [t % self.config.vocab_size for t in raw_ids] or [getattr(tokenizer, "bos_token_id", 1) or 1]
        prompt_ids = torch.tensor([input_ids], dtype=torch.long, device=dev)
        B = prompt_ids.shape[0]

        # Check prompt semantics for action triggers (coding, calculator, bash, sql, tools)
        p_lower = prompt.lower()
        has_action_trigger = any(kw in p_lower for kw in (
            "python", "code", "script", "function", "def ", "calculate", "solve", "+", "-", "*", "/",
            "sqrt", "sql", "select ", "tool", "bash", "grep", "curl", "regex", "test", "assert", "datetime", "mermaid"
        ))
        is_pure_conversation = any(p_lower.strip().startswith(kw) for kw in ("hi", "hello", "hey", "good morning", "good evening", "how are you", "who are you", "what is earth", "why is the sky", "what is a pixel", "what is a computer port")) and not has_action_trigger
        action_intent = True if has_action_trigger else (False if is_pure_conversation else None)

        # 1. Sensory encoding & deliberation
        sensory_flux, sensory_kv = self.sensory_dnn(prompt_ids)
        prompt_mask_b = prompt_ids != 0
        prompt_mask = prompt_mask_b.float()
        safe_mask = torch.where(prompt_mask.sum(dim=1, keepdim=True) > 0, prompt_mask, torch.ones_like(prompt_mask))
        prompt_valid_mask = safe_mask.bool()
        prompt_centroid = self._recency_weighted_pool(sensory_flux, safe_mask)

        # Autonomous Temporal Decision: the model dynamically decides which heads emit
        g_th, g_ac, g_an = self.motor_decoder.compute_temporal_gates(prompt_centroid, action_trigger=action_intent)
        gate_think_val = float(g_th[0].item())
        gate_act_val = float(g_ac[0].item())
        gate_ans_val = float(g_an[0].item())

        emit_think = gate_think_val >= 0.35
        emit_act = gate_act_val >= 0.45
        emit_ans = gate_ans_val >= 0.35

        radial_profile = self._compute_radial_profile(dev, dtype=torch.float32)
        state = (prompt_centroid.unsqueeze(1).repeat(1, self.config.num_shells, 1).float() * radial_profile).to(prompt_centroid.dtype)

        cycles = self.config.thinking_cycles
        use_contract = getattr(self.config, "use_contractive_deliberation", True)
        delib_decay = getattr(self.config, "contractive_delib_decay", 0.75)
        init_scale = state.norm(p=2, dim=-1, keepdim=True) + 1e-8
        target_scale = init_scale if getattr(self.config, "preserve_shell_norm_clamp", True) else init_scale.mean(dim=1, keepdim=True)
        for cycle in range(cycles):
            raw_next = self.volumetric_core.deliberate_step(state)
            if use_contract:
                alpha = float(delib_decay ** cycle)
                updated = state + alpha * (raw_next - state)
                norm_up = updated.norm(p=2, dim=-1, keepdim=True) + 1e-8
                state = (updated / norm_up) * target_scale
            else:
                state = raw_next

        plan = self.motor_decoder.init_plan(B, dev) if self.config.use_plan else None
        refractory = torch.zeros(B, self.config.vocab_size, device=dev, dtype=state.dtype)
        tied_w = self.sensory_dnn.embedding.weight

        eos_id = getattr(tokenizer, "eos_token_id", 2) or 2
        tokens_think, tokens_act, tokens_ans = [], [], []
        causal_keys_list, causal_values_list, causal_mask_list = [], [], []
        L_prompt = sensory_kv[0].shape[2] if sensory_kv is not None else prompt_ids.shape[1]

        # Prepend silence/BOS slot 0 to match teacher-forcing layout (masked out from attention)
        dummy_pad = torch.zeros((B, 1), dtype=torch.long, device=dev)
        _, (sil_k, sil_v) = self.sensory_dnn(dummy_pad, pos_offset=L_prompt, is_causal=True)
        causal_keys_list.append(sil_k)
        causal_values_list.append(sil_v)
        causal_mask_list.append(torch.zeros((B, 1), dtype=torch.bool, device=dev))

        fin_think = not emit_think
        fin_act = not emit_act
        fin_ans = not emit_ans

        def _sample_from_logits(lg: torch.Tensor, prev_toks: List[int]) -> int:
            lg = lg.clone().squeeze(0)
            if prev_toks:
                for pt in set(prev_toks):
                    if lg[pt] > 0:
                        lg[pt] /= repetition_penalty
                    else:
                        lg[pt] *= repetition_penalty
            lg = lg / max(temperature, 1e-4)
            if top_k > 0:
                v, _ = torch.topk(lg, min(top_k, lg.size(-1)))
                lg[lg < v[-1]] = -float("Inf")
            probs = F.softmax(lg, dim=-1)
            return int(torch.multinomial(probs, num_samples=1, generator=generator).item())

        for t in range(max_new_tokens):
            last_tok = None
            if phased and emit_think and not fin_think:
                if tokens_think:
                    last_tok = tokens_think[-1]
            else:
                if not fin_ans and tokens_ans:
                    last_tok = tokens_ans[-1]
                elif not fin_act and tokens_act:
                    last_tok = tokens_act[-1]
                elif tokens_think:
                    last_tok = tokens_think[-1]
            feed = self.sensory_dnn.embedding(torch.tensor([[last_tok]], device=dev)).squeeze(1) if last_tok is not None else None

            # Causal KV cache for full autoregressive attention across emitted tokens
            causal_kv = (torch.cat(causal_keys_list, dim=2), torch.cat(causal_values_list, dim=2))
            causal_kv_mask = torch.cat(causal_mask_list, dim=1)

            _, efference, refractory, plan, h = self.motor_decoder(
                state=state,
                sensory_kv=sensory_kv,
                tied_embedding_weight=tied_w,
                plan=plan,
                refractory_trace=refractory,
                step_idx=t,
                auditory_feedback=feed,
                repetition_penalty=repetition_penalty,
                causal_kv=causal_kv,
                causal_kv_mask=causal_kv_mask,
                prompt_valid_mask=prompt_valid_mask,
                return_hidden=True,
            )

            # Tri-Head Simultaneous Emission
            l_th, l_ac, l_an = self.motor_decoder.emit_tri_head_logits(h, tied_w, temp=temperature)

            tok_th = None
            tok_ac = None
            tok_an = None

            if phased and emit_think and not fin_think:
                # Phase 1: Thinking scratchpad emission (populates causal KV buffer)
                tok_th = _sample_from_logits(l_th, tokens_think)
                if tok_th == eos_id:
                    fin_think = True
                else:
                    tokens_think.append(tok_th)
                emitted_tok = tok_th if (tok_th is not None and tok_th != eos_id) else None
            else:
                # Phase 2 (or unphased): Action & Answer emission cross-referencing prompt + scratchpad
                if not fin_act:
                    tok_ac = _sample_from_logits(l_ac, tokens_act)
                    if tok_ac == eos_id:
                        fin_act = True
                    else:
                        tokens_act.append(tok_ac)

                if not fin_ans:
                    tok_an = _sample_from_logits(l_an, tokens_ans)
                    if tok_an == eos_id:
                        fin_ans = True
                    else:
                        tokens_ans.append(tok_an)

                if not phased and not fin_think:
                    tok_th = _sample_from_logits(l_th, tokens_think)
                    if tok_th == eos_id:
                        fin_think = True
                    else:
                        tokens_think.append(tok_th)

                emitted_tok = (
                    tok_an
                    if not fin_ans and tok_an is not None and tok_an != eos_id
                    else (
                        tok_ac
                        if not fin_act and tok_ac is not None and tok_ac != eos_id
                        else (
                            tok_th
                            if not fin_think and tok_th is not None and tok_th != eos_id
                            else None
                        )
                    )
                )

            if emitted_tok is not None:
                _, (tok_k, tok_v) = self.sensory_dnn(
                    torch.tensor([[emitted_tok]], device=dev),
                    pos_offset=L_prompt + t + 1,
                    is_causal=True,
                )
                causal_keys_list.append(tok_k)
                causal_values_list.append(tok_v)
                causal_mask_list.append(torch.ones((B, 1), dtype=torch.bool, device=dev))

            if fin_think and fin_act and fin_ans:
                break

            # Advance state manifold (if enabled)
            if getattr(self.config, "use_per_token_efference", False):
                state = self.volumetric_core.step_efference_fast(state, efference)

        # Decode all 3 simultaneous streams
        text_think = tokenizer.decode(tokens_think, skip_special_tokens=True).strip() if emit_think else ""
        text_act = tokenizer.decode(tokens_act, skip_special_tokens=True).strip() if emit_act else ""
        text_ans = tokenizer.decode(tokens_ans, skip_special_tokens=True).strip() if emit_ans else ""

        return {
            "thinking": text_think,
            "action": text_act,
            "answer": text_ans,
            "temporal_decisions": {
                "think": emit_think,
                "act": emit_act,
                "answer": emit_ans,
                "gates": {
                    "p_think": gate_think_val,
                    "p_act": gate_act_val,
                    "p_ans": gate_ans_val,
                }
            }
        }


def build_spheroid_v5(preset: str = "v5_compact", **kwargs) -> CerebroSpheroidV5:
    """Factory helper to build a CerebroSpheroid V5 model from presets."""
    if preset in PRESETS_V5:
        p_cfg = PRESETS_V5[preset].copy()
        p_cfg.update(kwargs)
        cfg = ModelConfigV5(**p_cfg)
    else:
        cfg = ModelConfigV5(**kwargs)
    return CerebroSpheroidV5(config=cfg)


@torch.no_grad()
def compute_manifold_diagnostics(
    model: CerebroSpheroidV5,
    state: torch.Tensor,
) -> Dict[str, Union[float, List[float]]]:
    """
    Computes geometric diagnostics across all concentric spheroid shells.
    Tracks:
    - Effective dimensionality / rank per shell via SVD eigenvalues
    - Shell RMS energy propagation (thalamic core -> cortical surface)
    - Inter-shell cosine similarity (radial wave convection smoothness)
    """
    batch_size, num_shells, shell_dim = state.shape
    state_f = state.float()

    effective_ranks = []
    rms_per_shell = []
    for k in range(num_shells):
        s_k = state_f[:, k, :]
        rms = s_k.pow(2).mean().sqrt().item()
        rms_per_shell.append(rms)

        if batch_size > 1:
            s_centered = s_k - s_k.mean(dim=0, keepdim=True)
            try:
                s_vals = torch.linalg.svdvals(s_centered)
                s2 = s_vals.pow(2)
                rank = (s2.sum().pow(2) / (s2.pow(2).sum() + 1e-9)).item() if s2.sum().item() >= 1e-6 else 1.0
            except Exception:
                rank = 1.0
        else:
            rank = 1.0
        effective_ranks.append(rank)

    adjacent_cosines = []
    for k in range(num_shells - 1):
        s_curr = state_f[:, k, :]
        s_next = state_f[:, k + 1, :]
        cos = F.cosine_similarity(s_curr, s_next, dim=-1).mean().item()
        adjacent_cosines.append(cos)

    return {
        "mean_effective_rank": float(sum(effective_ranks) / len(effective_ranks)),
        "min_effective_rank": float(min(effective_ranks)),
        "effective_ranks": effective_ranks,
        "mean_shell_rms": float(sum(rms_per_shell) / len(rms_per_shell)),
        "shell_rms": rms_per_shell,
        "mean_adjacent_cosine": float(sum(adjacent_cosines) / len(adjacent_cosines)) if adjacent_cosines else 1.0,
        "adjacent_cosines": adjacent_cosines,
    }


def _extract_raw_v5_state(ckpt_or_state: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Unwraps nested checkpoint payloads into (raw_state_dict, metadata_dict)."""
    if not isinstance(ckpt_or_state, dict):
        return {}, {}
    for key in ("model_state", "model_state_dict", "state_dict"):
        if key in ckpt_or_state and isinstance(ckpt_or_state[key], dict):
            return ckpt_or_state[key], ckpt_or_state
    return ckpt_or_state, {}


def infer_v5_config_from_state_dict(
    ckpt_or_state: Dict[str, Any],
    default_preset: str = "v5_small",
    vocab_size_override: Optional[int] = None,
    preset_name: Optional[str] = None,
    **overrides: Any,
) -> ModelConfigV5:
    """Infers a compatible ModelConfigV5 from either a PyTorch or JAX V5 checkpoint state dict."""
    raw_state, meta = _extract_raw_v5_state(ckpt_or_state)
    inner_meta = meta.get("meta", {}) if isinstance(meta.get("meta"), dict) else {}
    if preset_name is None:
        preset_name = (
            meta.get("model_preset")
            or meta.get("preset")
            or inner_meta.get("target_config")
            or meta.get("target_config")
            or default_preset
        )
    if preset_name in ("tpu_v5e_1", "tpu_v6e_1", "tpu_v6e", "tpu", "v5_tpu"):
        preset_name = "v5_small"
    cfg_kwargs = PRESETS_V5.get(preset_name, PRESETS_V5.get(default_preset, PRESETS_V5["v5_small"])).copy()

    # Preserve architectural flags explicitly stored in PyTorch checkpoint metadata
    saved_cfg = meta.get("config") or meta.get("model_config")
    if saved_cfg is not None:
        valid_fields = {f.name for f in fields(ModelConfigV5)}
        saved_dict = asdict(saved_cfg) if is_dataclass(saved_cfg) else (dict(saved_cfg) if isinstance(saved_cfg, dict) else {})
        for k, v in saved_dict.items():
            if k in valid_fields:
                cfg_kwargs[k] = v

    is_jax_ckpt = any(k.startswith(("sensory.", "core.", "motor.")) for k in raw_state.keys())
    if is_jax_ckpt:
        # Pure JAX TPU checkpoints omit PyTorch-only modules and RoPE/Top-K/Energy additions
        if "sensory.out_self.weight" not in raw_state and "sensory_dnn.out_self.weight" not in raw_state and saved_cfg is None:
            cfg_kwargs["use_sensory_self_attn"] = False
        # Older TPU checkpoints never applied RoPE.  New TPU runs persist this
        # explicit flag so PyTorch inference preserves their trained attention
        # geometry instead of silently disabling it.
        cfg_kwargs["use_rope"] = bool(meta.get("use_rope", True))
        cfg_kwargs["top_k_resonance"] = int(meta.get("top_k_resonance", 16))
        cfg_kwargs["use_deliberation_probe"] = bool("core.deliberation_probe.weight" in raw_state or "deliberation_probe.weight" in raw_state)
        cfg_kwargs["use_adaptive_thinking"] = bool("core.halting_gate.weight" in raw_state or "halting_gate.weight" in raw_state)
        cfg_kwargs["use_sync_inward_cascade"] = bool("volumetric_core.sync_inward_alpha" in raw_state or "core.sync_inward_alpha" in raw_state)
        cfg_kwargs["use_sparse_mot"] = False
        cfg_kwargs["use_energy_regularization"] = False
    elif saved_cfg is None and raw_state:
        if preset_name in ("v5_small", "tpu_v5e_1", "tpu_v6e_1"):
            cfg_kwargs["use_rope"] = True
            cfg_kwargs["top_k_resonance"] = 16
        if "sensory_dnn.out_self.weight" not in raw_state:
            cfg_kwargs["use_sensory_self_attn"] = False
        if "volumetric_core.tract_router.weight" not in raw_state:
            cfg_kwargs["use_sparse_mot"] = False
        if "deliberation_probe.weight" not in raw_state and "core.deliberation_probe.weight" not in raw_state:
            cfg_kwargs["use_deliberation_probe"] = False
        if "halting_gate.weight" not in raw_state and "core.halting_gate.weight" not in raw_state:
            cfg_kwargs["use_adaptive_thinking"] = False

    emb = raw_state.get("sensory_dnn.embedding.weight", raw_state.get("sensory.embedding.weight"))
    if emb is not None and hasattr(emb, "shape") and len(emb.shape) == 2:
        cfg_kwargs["vocab_size"] = int(emb.shape[0])
        s_dim = int(emb.shape[1])
        cfg_kwargs["surface_dim"] = s_dim
        for _, p_vals in PRESETS_V5.items():
            if p_vals.get("surface_dim") == s_dim and "num_heads" in p_vals:
                cfg_kwargs["num_heads"] = p_vals["num_heads"]
                break

    rad_in = raw_state.get("volumetric_core.radial_in_proj.weight", raw_state.get("core.radial_in_proj.weight"))
    if rad_in is not None and hasattr(rad_in, "shape") and len(rad_in.shape) == 2:
        cfg_kwargs["radial_dim"] = int(rad_in.shape[0])

    phase_embed = raw_state.get("motor_decoder.phase_embed.weight", raw_state.get("motor.phase_embed.weight"))
    if phase_embed is not None and hasattr(phase_embed, "shape") and len(phase_embed.shape) == 2:
        cfg_kwargs["max_phase_steps"] = int(phase_embed.shape[0])

    pos_embed = raw_state.get("sensory_dnn.pos_embed.weight", raw_state.get("sensory.pos_embed.weight"))
    if pos_embed is not None and hasattr(pos_embed, "shape") and len(pos_embed.shape) == 2:
        cfg_kwargs["sensory_position_steps"] = int(pos_embed.shape[0])

    # Infer num_sensory_layers from extra_layers.<idx> keys so checkpoints trained with
    # num_sensory_layers=1 do not silently instantiate uninitialized extra_layers.
    extra_layer_indices = []
    for k in raw_state.keys():
        for prefix in ("sensory_dnn.extra_layers.", "sensory.extra_layers."):
            if k.startswith(prefix):
                rest = k[len(prefix):]
                idx_str = rest.split(".", 1)[0]
                if idx_str.isdigit():
                    extra_layer_indices.append(int(idx_str))
    if extra_layer_indices:
        cfg_kwargs["num_sensory_layers"] = max(extra_layer_indices) + 2
    elif raw_state and (
        "sensory.out_self.weight" in raw_state or "sensory_dnn.out_self.weight" in raw_state
    ) and (not isinstance(saved_cfg, dict) or "num_sensory_layers" not in saved_cfg):
        cfg_kwargs["num_sensory_layers"] = 1

    shell_gains = raw_state.get("volumetric_core.shell_gains", raw_state.get("core.shell_gains"))
    if shell_gains is not None and hasattr(shell_gains, "shape"):
        cfg_kwargs["num_shells"] = int(shell_gains.shape[0])

    sc_w = raw_state.get("volumetric_core.shortcut_weight", raw_state.get("core.shortcut_weight"))
    if sc_w is not None and hasattr(sc_w, "shape"):
        num_tracts = int(sc_w.shape[0])
        cfg_kwargs["num_shortcut_tracts"] = num_tracts
        cfg_kwargs["top_k_tracts"] = min(cfg_kwargs.get("top_k_tracts", 24), num_tracts)

    has_head = "motor_decoder.head.weight" in raw_state
    has_affine = ("motor_decoder.affine_scale" in raw_state) or ("motor.affine_scale" in raw_state)
    if has_affine:
        cfg_kwargs["use_tied_embeddings"] = True
    elif has_head:
        cfg_kwargs["use_tied_embeddings"] = False

    if vocab_size_override is not None:
        cfg_kwargs["vocab_size"] = int(vocab_size_override)
    cfg_kwargs.update(overrides)
    return ModelConfigV5(**cfg_kwargs)


def _to_torch_tensor(val: Any) -> Optional[torch.Tensor]:
    """Converts Python/NumPy/JAX/ml_dtypes bfloat16 arrays safely to a torch.Tensor."""
    if isinstance(val, torch.Tensor):
        return val
    try:
        return torch.as_tensor(val)
    except Exception:
        try:
            import numpy as np
            if "bfloat16" in str(getattr(val, "dtype", "")):
                u16 = np.ascontiguousarray(np.asarray(val).view(np.uint16))
                return torch.from_numpy(u16).view(torch.bfloat16)
            return torch.as_tensor(np.asarray(val, dtype=np.float32))
        except Exception:
            return None


def _adapt_jax_state_to_torch(raw_state: Dict[str, Any], target_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Maps JAX-format V5 state dicts (sensory.*/core.*/motor.*, 3D intra_swiglu) to PyTorch keys/layouts."""
    mapped: Dict[str, torch.Tensor] = {}

    for k, v in raw_state.items():
        t = _to_torch_tensor(v)
        if t is None:
            continue

        if k == "core.intra_norms.weight" and t.ndim == 2:
            for idx in range(t.shape[0]):
                mapped[f"volumetric_core.intra_norms.{idx}.weight"] = t[idx]
            continue

        if k.startswith("core.intra_swiglu.") and t.ndim == 3:
            suffix = k.split(".")[-1]
            proj_name = {"w_gate": "fc_gate", "w_val": "fc_val", "w_down": "fc_down"}.get(suffix)
            if proj_name is not None:
                for idx in range(t.shape[0]):
                    mapped[f"volumetric_core.intra_shell_swiglu.{idx}.{proj_name}.weight"] = t[idx].transpose(-2, -1).contiguous()
                continue

        if k.startswith("core.sync_inward_phi.") and t.ndim == 3:
            suffix = k.split(".")[-1]
            proj_name = {"w_gate": "fc_gate", "w_val": "fc_val", "w_down": "fc_down"}.get(suffix)
            if proj_name is not None:
                for idx in range(t.shape[0]):
                    mapped[f"volumetric_core.sync_inward_phi.{idx}.{proj_name}.weight"] = t[idx].transpose(-2, -1).contiguous()
                continue

        if k.startswith("perceptual."):
            perc_map = {
                "perceptual.norm_in.weight": "perceptual_projector.0.weight",
                "perceptual.linear.weight": "perceptual_projector.1.weight",
                "perceptual.swiglu.fc_gate.weight": "perceptual_projector.2.fc_gate.weight",
                "perceptual.swiglu.fc_val.weight": "perceptual_projector.2.fc_val.weight",
                "perceptual.swiglu.fc_down.weight": "perceptual_projector.2.fc_down.weight",
                "perceptual.norm_out.weight": "perceptual_projector.3.weight",
            }
            if k in perc_map:
                mapped[perc_map[k]] = t
                continue

        if k.startswith("motor.mtp."):
            parts = k.split(".")
            if len(parts) >= 4 and parts[2].isdigit():
                m_idx = int(parts[2]) - 1
                rest = ".".join(parts[3:])
                if rest in ("fc_gate.weight", "fc_val.weight", "fc_down.weight"):
                    mapped[f"mtp_heads.{m_idx}.swiglu.{rest}"] = t
                elif rest == "norm.weight":
                    mapped[f"mtp_heads.{m_idx}.norm_out.weight"] = t
                else:
                    mapped[f"mtp_heads.{m_idx}.{rest}"] = t
                continue

        if k.startswith("sensory."):
            dst_k = "sensory_dnn." + k[len("sensory.") :]
        elif k.startswith("core."):
            sub = k[len("core.") :]
            if sub in ("deliberation_probe.weight", "deliberation_probe_norm.weight", "evidence_core_gate", "halting_gate.weight", "halting_gate.bias"):
                dst_k = sub
            else:
                dst_k = "volumetric_core." + sub
        elif k.startswith("motor."):
            sub = k[len("motor.") :]
            if sub.startswith("swiglu.") and f"motor_decoder.motor_{sub}" in target_sd:
                dst_k = f"motor_decoder.motor_{sub}"
            else:
                dst_k = f"motor_decoder.{sub}"
        else:
            dst_k = k
        mapped[dst_k] = t

    if "volumetric_core.radial_up_out.weight" not in mapped and "volumetric_core.radial_up.weight" in mapped:
        mapped["volumetric_core.radial_up_out.weight"] = mapped["volumetric_core.radial_up.weight"].clone()

    if "motor_decoder.affine_scale" in mapped:
        base_affine = mapped["motor_decoder.affine_scale"]
        for tri_k in ("motor_decoder.affine_think", "motor_decoder.affine_act", "motor_decoder.affine_answer"):
            if tri_k not in mapped:
                mapped[tri_k] = torch.ones_like(base_affine)

    return mapped


def load_v5_checkpoint_into_torch(
    model: CerebroSpheroidV5,
    ckpt_or_state: Union[str, os.PathLike, Dict[str, Any]],
    verbose: bool = True,
) -> Tuple[int, int]:
    """Loads either PyTorch or JAX V5 checkpoints (dict or `.safetensors` / `.safetensors.zip` / `.pt` path)
    into CerebroSpheroidV5, returning (loaded, total) tensor counts.
    """
    if isinstance(ckpt_or_state, (str, os.PathLike)):
        from src.jax.checkpoint import load_raw_checkpoint_dict
        ckpt_or_state = load_raw_checkpoint_dict(str(ckpt_or_state))
    raw_state, _ = _extract_raw_v5_state(ckpt_or_state)
    target_sd = model.state_dict()
    is_jax_format = any(k.startswith(("sensory.", "core.", "motor.")) for k in raw_state.keys())
    adapted = _adapt_jax_state_to_torch(raw_state, target_sd) if is_jax_format else dict(raw_state)

    if "volumetric_core.radial_up_out.weight" not in adapted and "volumetric_core.radial_up.weight" in adapted:
        adapted["volumetric_core.radial_up_out.weight"] = adapted["volumetric_core.radial_up.weight"].clone()

    if "motor_decoder.affine_scale" in adapted:
        base_affine = adapted["motor_decoder.affine_scale"]
        for tri_k in ("motor_decoder.affine_think", "motor_decoder.affine_act", "motor_decoder.affine_answer"):
            if tri_k not in adapted and tri_k in target_sd:
                adapted[tri_k] = torch.ones_like(base_affine)

    filtered: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for k, dst_tensor in target_sd.items():
        if k not in adapted:
            continue
        src_val = adapted[k]
        src_tensor = _to_torch_tensor(src_val)
        if src_tensor is None:
            skipped.append(f"{k} (unsupported type {type(src_val).__name__})")
            continue
        if src_tensor.shape != dst_tensor.shape and dst_tensor.ndim == 0 and src_tensor.numel() == 1:
            src_tensor = src_tensor.reshape(())
        if src_tensor.shape == dst_tensor.shape:
            filtered[k] = src_tensor.to(device=dst_tensor.device, dtype=dst_tensor.dtype)
        elif k in ("sensory_dnn.pos_embed.weight", "motor_decoder.phase_embed.weight") and src_tensor.ndim == 2 and src_tensor.shape[1] == dst_tensor.shape[1]:
            buf = dst_tensor.clone()
            rows = min(src_tensor.shape[0], dst_tensor.shape[0])
            buf[:rows] = src_tensor[:rows].to(device=dst_tensor.device, dtype=dst_tensor.dtype)
            filtered[k] = buf
        else:
            skipped.append(f"{k} ({tuple(src_tensor.shape)} vs {tuple(dst_tensor.shape)})")

    if filtered:
        model.load_state_dict(filtered, strict=False)

    # Preserve custom axonal shortcut topology if provided in JAX/Torch state dict
    for buf_name in ("src_indices", "dst_indices"):
        key_torch = f"volumetric_core.{buf_name}"
        if key_torch in adapted:
            dst_buf = getattr(model.volumetric_core, buf_name)
            src_idx_t = torch.as_tensor(adapted[key_torch], dtype=torch.long, device=dst_buf.device)
            if src_idx_t.shape == dst_buf.shape:
                dst_buf.copy_(src_idx_t)

    # Safety net: if sensory self-attn is active yet absent from checkpoint, zero out_self so residual starts at identity
    if (
        getattr(model.sensory_dnn, "out_self", None) is not None
        and "sensory_dnn.out_self.weight" not in filtered
    ):
        nn.init.zeros_(model.sensory_dnn.out_self.weight)

    if verbose:
        fmt_tag = "JAX->PyTorch adapted" if is_jax_format else "PyTorch"
        print(f"✓ Loaded {len(filtered)}/{len(target_sd)} tensors into CerebroSpheroidV5 ({fmt_tag})")
        if skipped:
            print(f"ℹ️ Skipped shape mismatches: {skipped[:5]}")

    return len(filtered), len(target_sd)
