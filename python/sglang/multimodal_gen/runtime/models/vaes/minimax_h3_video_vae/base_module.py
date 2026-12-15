# SPDX-License-Identifier: Apache-2.0
# Transformer building blocks for the MiniMax H3 visual VAE ViT decoder.
import functools
import math
from contextlib import nullcontext
from typing import Optional

import torch
import torch.nn as nn
from diffusers.utils.torch_utils import maybe_allow_in_graph

from sglang.kernels.ops import diffusion as diffusion_ops
from sglang.kernels.ops.activation.activation import (
    silu_and_mul_with_activation_rounding,
)
from sglang.kernels.ops.diffusion import try_fused_scaled_residual_add_exact
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.layers.activation import SiluAndMul
from sglang.multimodal_gen.runtime.platforms import current_platform

from .attention import Attention


def _vit_norm_input(module, hidden_states):
    if envs.MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM:
        return hidden_states.float()
    return hidden_states.to(getattr(module.weight, "dtype", hidden_states.dtype))


def _scaled_residual_add(residual, x, scale, bias=None):
    fused = try_fused_scaled_residual_add_exact(residual, x, scale, bias=bias)
    if fused is not None:
        return fused
    if bias is not None:
        x = x + bias
    return residual + x * scale


@functools.lru_cache(maxsize=1)
def _is_sm120() -> bool:
    return bool(current_platform.is_sm120())


def _unfused_bias_linear_split(
    linear: nn.Linear, hidden_states: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run ``linear`` without its bias add on SM12.x so the next fused kernel
    can fold the bias in registers, avoiding a standalone bias kernel.

    For the decoder's w2 shape ([~1800, 8192] x [8192, 2048], fp16/bf16) the
    fused ``addmm`` epilogue makes cuBLAS on a GB10 pick a 16x16 wmma kernel
    that runs at 14 TFLOPS; the same product without the fused bias runs at
    76-91 TFLOPS.
    """
    if (
        linear.bias is None
        or not hidden_states.is_cuda
        or hidden_states.dtype != linear.weight.dtype
        or linear.bias.dtype != linear.weight.dtype
        or not _is_sm120()
    ):
        return linear(hidden_states), None
    return torch.matmul(hidden_states, linear.weight.t()), linear.bias


def _unfused_bias_linear(
    linear: nn.Linear, hidden_states: torch.Tensor
) -> torch.Tensor:
    out, bias = _unfused_bias_linear_split(linear, hidden_states)
    if bias is not None:
        out += bias
    return out


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_out: Optional[int] = None,
        mult: int = 4,
        activation_fn: str = "silu",
        bias: bool = True,
        use_gated: bool = True,
        glu_balanced: bool = False,
    ):
        super().__init__()
        ratio = 2 / 3 if (use_gated and glu_balanced) else 1
        inner_dim = round(dim * mult * ratio)
        dim_out = dim_out if dim_out is not None else dim
        self.use_gated = use_gated

        if use_gated:
            self.w1 = nn.Linear(dim, inner_dim * 2, bias=bias)
        else:
            self.w1 = nn.Linear(dim, inner_dim, bias=bias)

        if activation_fn == "silu":
            self.act_fn = nn.SiLU()
        elif activation_fn == "gelu":
            self.act_fn = nn.GELU()
        elif activation_fn == "gelu-approximate":
            self.act_fn = nn.GELU(approximate="tanh")
        else:
            raise ValueError(f"Unsupported activation function: {activation_fn}")

        self.silu_and_mul = (
            SiluAndMul()
            if use_gated and activation_fn == "silu" and current_platform.is_npu()
            else None
        )

        self.w2 = nn.Linear(inner_dim, dim_out, bias=bias)
        self._w1_swiglu_reordered = False
        self._register_state_dict_hook(self._export_canonical_w1_state_dict)
        self.w1.weight.weight_loader = self._load_w1_param
        if self.w1.bias is not None:
            self.w1.bias.weight_loader = self._load_w1_param

    def _load_w1_param(
        self, param: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        self._restore_w1_canonical_layout()
        if param.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for FeedForward.w1 parameter: "
                f"model={param.shape}, loaded={loaded_weight.shape}"
            )
        param.data.copy_(loaded_weight.to(device=param.device, dtype=param.dtype))

    @staticmethod
    def _export_canonical_w1_state_dict(module, destination, prefix, local_metadata):
        if not module._w1_swiglu_reordered:
            return destination
        from sglang.kernels.ops.gemm.gb10_cute_fp16 import swiglu_uninterleave_rows

        for suffix in ("w1.weight", "w1.bias"):
            key = prefix + suffix
            tensor = destination.get(key)
            if tensor is not None:
                destination[key] = swiglu_uninterleave_rows(tensor)
        return destination

    def _restore_w1_canonical_layout(self) -> None:
        if not self._w1_swiglu_reordered:
            return
        from sglang.kernels.ops.gemm.gb10_cute_fp16 import swiglu_uninterleave_rows

        self.w1.weight.data.copy_(swiglu_uninterleave_rows(self.w1.weight.data))
        if self.w1.bias is not None:
            self.w1.bias.data.copy_(swiglu_uninterleave_rows(self.w1.bias.data))
        self._w1_swiglu_reordered = False

    def _load_from_state_dict(self, *args, **kwargs):
        self._restore_w1_canonical_layout()
        return super()._load_from_state_dict(*args, **kwargs)

    def _try_gb10_cute_fp16_swiglu(
        self, hidden_states: torch.Tensor, *, allow_fused_swiglu: bool
    ) -> torch.Tensor | None:
        if (
            not allow_fused_swiglu
            or not self.use_gated
            or not isinstance(self.act_fn, nn.SiLU)
            or self.training
            or torch.is_grad_enabled()
            or self.w1._forward_pre_hooks
            or self.w1._forward_hooks
            or not hidden_states.is_contiguous()
        ):
            return None
        from sglang.kernels.ops.gemm import gb10_cute_fp16 as g

        x2d = hidden_states.reshape(-1, hidden_states.shape[-1])
        if not g.eligible(x2d, self.w1.weight, self.w1.bias):
            return None
        if not self._w1_swiglu_reordered:
            order = g.swiglu_interleave_order(
                self.w1.weight.shape[0], self.w1.weight.device
            )
            self.w1.weight.data.copy_(self.w1.weight.data[order])
            self.w1.weight.weight_loader = self._load_w1_param
            if self.w1.bias is not None:
                self.w1.bias.data.copy_(self.w1.bias.data[order])
                self.w1.bias.weight_loader = self._load_w1_param
            self._w1_swiglu_reordered = True
        out2d = g.fp16_cute_mm_swiglu(x2d, self.w1.weight, self.w1.bias)
        return out2d.view(*hidden_states.shape[:-1], out2d.shape[-1])

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        defer_bias: bool = False,
        allow_fused_swiglu: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        fused = self._try_gb10_cute_fp16_swiglu(
            hidden_states, allow_fused_swiglu=allow_fused_swiglu
        )
        if fused is not None:
            hidden_states = fused
        else:
            hidden_states = self.w1(hidden_states)
            if self._w1_swiglu_reordered:
                from sglang.kernels.ops.gemm.gb10_cute_fp16 import swiglu_uninterleave

                hidden_states = swiglu_uninterleave(hidden_states)

            if self.use_gated:
                if (
                    isinstance(self.act_fn, nn.SiLU)
                    and hidden_states.is_cuda
                    and hidden_states.dtype in (torch.float16, torch.bfloat16)
                    and hidden_states.is_contiguous()
                    and hidden_states.shape[-1] % 32 == 0
                ):
                    hidden_states = silu_and_mul_with_activation_rounding(hidden_states)
                elif self.silu_and_mul is not None:
                    hidden_states = self.silu_and_mul(hidden_states)
                else:
                    gate, hidden_states = hidden_states.chunk(2, dim=-1)
                    hidden_states = self.act_fn(gate).mul_(hidden_states)
            else:
                hidden_states = self.act_fn(hidden_states)

        if defer_bias:
            return _unfused_bias_linear_split(self.w2, hidden_states)
        hidden_states = _unfused_bias_linear(self.w2, hidden_states)
        return hidden_states


class RotaryEmbeddingND(nn.Module):
    def __init__(self, dim, rotary_base=10000, n_dim=3, use_angle=False):
        super().__init__()
        self.dim = dim
        self.n_dim = n_dim

        if dim % (2 * n_dim) != 0:
            raise ValueError(
                f"head_dim {dim} must be divisible by 2 * n_dim {2 * n_dim}"
            )

        if use_angle:
            self.angle_scale = 2.0 * math.pi
        else:
            self.angle_scale = 1.0

        inv_freq = 1 / rotary_base ** torch.arange(
            0, 1, 2 * n_dim / dim, dtype=torch.float32
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, img_ids):
        B, N, D = img_ids.shape
        if D != self.n_dim:
            raise ValueError(f"Expected {self.n_dim} dimensions, got {D}")

        autocast_context = (
            torch.autocast("cuda", enabled=False) if img_ids.is_cuda else nullcontext()
        )
        with autocast_context:
            angles = (
                self.angle_scale
                * img_ids[:, :, :, None]
                * self.inv_freq.to(img_ids.device)[None, None, None, :]
            )
            angles = angles.flatten(2, 3)
            angles = angles.tile(2)
            angles = angles.unsqueeze(2)

            cos = torch.cos(angles)
            sin = torch.sin(angles)

        return cos.to(dtype=img_ids.dtype), sin.to(dtype=img_ids.dtype)


@maybe_allow_in_graph
class TransformerBlock(nn.Module):
    def __init__(
        self,
        heads: int,
        dim_head: int,
        embed_dim: Optional[int] = None,
        ffn_glu_balanced: bool = False,
        norm_type: str = "layer_norm",
        norm_affine: bool = True,
        qk_norm_type: str = "rms_norm",
        qk_norm_affine: bool = False,
        ffn_activation_fn: str = "silu",
        ffn_use_gated: bool = True,
        use_scale: bool = True,
        bias: bool = True,
        eps: float = 1e-5,
        **kwargs,
    ):
        super().__init__()
        dim = embed_dim if embed_dim is not None else dim_head * heads
        self.use_scale = use_scale

        if norm_type == "layer_norm":
            norm_class = nn.LayerNorm
        elif norm_type == "rms_norm":
            norm_class = nn.RMSNorm
        else:
            raise ValueError(f"unknown norm_type {norm_type}")

        self.norm1 = norm_class(
            dim,
            elementwise_affine=norm_affine,
            eps=eps,
        )
        self.attn = Attention(
            heads=heads,
            dim_head=dim_head,
            embed_dim=dim,
            qk_norm_type=qk_norm_type,
            qk_norm_affine=qk_norm_affine,
            bias=bias,
            eps=eps,
            **kwargs,
        )
        if use_scale:
            self.scale1 = nn.Parameter(torch.zeros(dim))

        self.norm2 = norm_class(
            dim,
            elementwise_affine=norm_affine,
            eps=eps,
        )
        self.ff = FeedForward(
            dim=dim,
            activation_fn=ffn_activation_fn,
            bias=bias,
            use_gated=ffn_use_gated,
            glu_balanced=ffn_glu_balanced,
        )
        if use_scale:
            self.scale2 = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        rotary_pos_emb: Optional[torch.FloatTensor] = None,
        *,
        fused_norm: bool = False,
        pending: torch.Tensor | None = None,
        pending_scale: torch.Tensor | None = None,
        pending_bias: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ):
        if fused_norm:
            # out_dtype: dtype the normed rows are stored in (None = FP32 after
            # a residual add, the input dtype otherwise). Block 0's standalone
            # h3_vae_rmsnorm keeps FP32 output on CUDA so ptxas reduction order
            # stays bitwise identical to the reference path.
            if pending is None:
                first_out_dtype = out_dtype if current_platform.is_rocm() else None
                normed = diffusion_ops.h3_vae_rmsnorm(
                    hidden_states, self.norm1.weight, self.norm1.eps, first_out_dtype
                )
            else:
                hidden_states, normed = diffusion_ops.h3_vae_scale_add_rmsnorm(
                    hidden_states,
                    pending,
                    pending_scale,
                    self.norm1.weight,
                    self.norm1.eps,
                    out_dtype=out_dtype or torch.float32,
                    bias=pending_bias,
                )
            attn_output = self.attn(normed, rotary_pos_emb)
            hidden_states, normed = diffusion_ops.h3_vae_scale_add_rmsnorm(
                hidden_states,
                attn_output,
                self.scale1,
                self.norm2.weight,
                self.norm2.eps,
                out_dtype=out_dtype or torch.float32,
            )
            pending, next_bias = self.ff(
                normed,
                defer_bias=True,
                allow_fused_swiglu=not (
                    self._forward_pre_hooks or self._forward_hooks
                ),
            )
            # the next block consumes scale/bias after offload post-hooks release
            # this block's storage, so keep independent copies across that boundary
            scale = self.scale2.clone() if self._forward_hooks else self.scale2
            if next_bias is not None and self._forward_hooks:
                next_bias = next_bias.clone()
            return hidden_states, pending, scale, next_bias

        norm_hidden_states = self.norm1(_vit_norm_input(self.norm1, hidden_states)).to(
            hidden_states.dtype
        )
        attn_output = self.attn(norm_hidden_states, rotary_pos_emb)
        if self.use_scale:
            hidden_states = _scaled_residual_add(
                hidden_states, attn_output, self.scale1
            )
        else:
            hidden_states = hidden_states + attn_output

        norm_hidden_states = self.norm2(_vit_norm_input(self.norm2, hidden_states)).to(
            hidden_states.dtype
        )
        ff_output = self.ff(norm_hidden_states)
        if self.use_scale:
            hidden_states = _scaled_residual_add(hidden_states, ff_output, self.scale2)
        else:
            hidden_states = hidden_states + ff_output

        return hidden_states
