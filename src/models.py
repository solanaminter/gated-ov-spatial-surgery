"""Parameter-matched Standard MHA, QK-Norm MHA, Head-wise Gated Attention, and Element-wise Gated Attention.

Implements causal Pre-LN Transformers with RoPE and built-in OV-circuit surgical hooks
(head zero-ablation, scalar sign-inversion, and counterfactual head path patching).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.datasets import INPUT_DIM, NUM_OBJ_CLASSES


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


def apply_rope(q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D Rotary Positional Embeddings to q, k of shape (B, H, T, D)."""
    B, H, T, D = q.shape
    half = D // 2
    device = q.device
    dtype = q.dtype

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    positions = torch.arange(T, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, half)
    cos = freqs.cos().to(dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype)[None, None, :, :]

    def rotate(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half : 2 * half]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    return rotate(q), rotate(k)


class CausalSpatialAttention(nn.Module):
    """Multi-head causal self-attention supporting Standard, QK-Norm, Head-Gated, and Elem-Gated."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        variant: str = "standard",
        dropout: float = 0.05,
        layer_idx: int = 0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        assert variant in ("standard", "qknorm", "gated_head", "gated_elem")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.variant = variant
        self.layer_idx = layer_idx

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        if variant == "qknorm":
            self.q_norm = RMSNorm(self.d_head)
            self.k_norm = RMSNorm(self.d_head)
        else:
            self.q_norm = None
            self.k_norm = None

        if variant == "gated_elem":
            self.w_g = nn.Linear(d_model, d_model, bias=True)
            nn.init.zeros_(self.w_g.bias)
        elif variant == "gated_head":
            self.w_g = nn.Linear(d_model, n_heads, bias=True)
            nn.init.zeros_(self.w_g.bias)
        else:
            self.w_g = None

        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        head_scales: Optional[Dict[Tuple[int, int], float]] = None,
        head_patches: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        return_internals: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, C = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, T, Dh)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k = apply_rope(q, k)

        scale = 1.0 / math.sqrt(self.d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, H, T, T)

        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))

        if key_padding_mask is not None:
            # key_padding_mask: (B, T) with 1 for valid, 0 for pad
            pad_mask = (key_padding_mask == 0)[:, None, None, :]
            scores = scores.masked_fill(pad_mask, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_probs = self.attn_drop(attn_weights)

        head_out = torch.matmul(attn_probs, v)  # (B, H, T, Dh)

        gate_vals = None
        if self.variant == "gated_elem":
            gate = torch.sigmoid(self.w_g(x)).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            head_out = head_out * gate
            gate_vals = gate
        elif self.variant == "gated_head":
            gate = torch.sigmoid(self.w_g(x)).transpose(1, 2).unsqueeze(-1)  # (B, H, T, 1)
            head_out = head_out * gate
            gate_vals = gate

        # Apply surgical head interventions (path patching and/or scalar scaling/ablation/inversion)
        if head_patches is not None or head_scales is not None:
            head_out = head_out.clone()
            if head_patches is not None:
                for (l_idx, h_idx), patch_tensor in head_patches.items():
                    if l_idx == self.layer_idx:
                        head_out[:, h_idx, :, :] = patch_tensor
            if head_scales is not None:
                for (l_idx, h_idx), alpha in head_scales.items():
                    if l_idx == self.layer_idx:
                        head_out[:, h_idx, :, :] = head_out[:, h_idx, :, :] * alpha

        merged = head_out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_drop(self.w_o(merged))

        internals = None
        if return_internals:
            internals = {
                "attn_weights": attn_weights.detach(),
                "head_out": head_out.detach(),  # (B, H, T, Dh)
                "gate": gate_vals.detach() if gate_vals is not None else None,
            }
        return out, internals


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        variant: str,
        dropout: float = 0.05,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSpatialAttention(
            d_model=d_model,
            n_heads=n_heads,
            variant=variant,
            dropout=dropout,
            layer_idx=layer_idx,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        head_scales: Optional[Dict[Tuple[int, int], float]] = None,
        head_patches: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        return_internals: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        attn_out, internals = self.attn(
            self.norm1(x),
            key_padding_mask=key_padding_mask,
            head_scales=head_scales,
            head_patches=head_patches,
            return_internals=return_internals,
        )
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, internals


class SpatialFrameTransformer(nn.Module):
    """Parameter-matched causal Transformer for 3D SE(3) spatial reference-frame tracking."""

    VARIANT_D_FF = {
        "standard": 640,
        "qknorm": 640,
        "gated_head": 636,
        "gated_elem": 544,  # Exact match for 192->192 element-wise gate matrix per layer
    }

    def __init__(
        self,
        variant: str = "standard",
        d_model: int = 192,
        n_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = self.VARIANT_D_FF[variant]

        self.input_proj = nn.Sequential(
            nn.Linear(INPUT_DIM, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=self.d_ff,
                    variant=variant,
                    dropout=dropout,
                    layer_idx=i,
                )
                for i in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

        # Separate linear readout heads for disentangled 3D factors
        self.head_rot6d = nn.Linear(d_model, 6)
        self.head_cam_pos = nn.Linear(d_model, 3)
        self.head_rel_pos = nn.Linear(d_model, 3)
        self.head_cum_yaw = nn.Linear(d_model, 2)
        self.head_obj_cls = nn.Linear(d_model, NUM_OBJ_CLASSES)
        self.head_frame = nn.Linear(d_model, 2)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        head_scales: Optional[Dict[Tuple[int, int], float]] = None,
        head_patches: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        return_internals: bool = False,
    ) -> Dict[str, torch.Tensor]:
        h = self.input_proj(x)
        all_internals: List[Dict[str, torch.Tensor]] = []
        for blk in self.blocks:
            h, internals = blk(
                h,
                key_padding_mask=mask,
                head_scales=head_scales,
                head_patches=head_patches,
                return_internals=return_internals,
            )
            if return_internals and internals is not None:
                all_internals.append(internals)

        h = self.final_norm(h)
        out: Dict[str, torch.Tensor] = {
            "rot6d": self.head_rot6d(h),
            "cam_pos": self.head_cam_pos(h),
            "rel_pos": self.head_rel_pos(h),
            "cum_yaw": self.head_cum_yaw(h),
            "obj_logits": self.head_obj_cls(h),
            "frame_logits": self.head_frame(h),
        }
        if return_internals:
            out["internals"] = all_internals
        return out

    @torch.no_grad()
    def get_ov_matrices(self) -> Dict[Tuple[int, int], torch.Tensor]:
        """Extract exact W_OV^(l,h) = W_O^(l,h) @ W_V^(l,h) matrices of shape (d_model, d_model)."""
        ov_dict: Dict[Tuple[int, int], torch.Tensor] = {}
        for l_idx, blk in enumerate(self.blocks):
            w_v = blk.attn.w_v.weight.detach()  # (d_model, d_model)
            w_o = blk.attn.w_o.weight.detach()  # (d_model, d_model)
            for h_idx in range(self.n_heads):
                s = h_idx * self.d_head
                e = (h_idx + 1) * self.d_head
                w_v_h = w_v[s:e, :]  # (d_head, d_model)
                w_o_h = w_o[:, s:e]  # (d_model, d_head)
                ov_dict[(l_idx, h_idx)] = w_o_h @ w_v_h
        return ov_dict
