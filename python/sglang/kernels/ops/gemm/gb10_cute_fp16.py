# SPDX-License-Identifier: Apache-2.0
"""Fused FP16 GEMM + bias + rounded SwiGLU in CuTe DSL for GB10 (SM121).

Reuses Sm120RowwiseGemmKernel with native SM120/SM121 TMA + FP16 MMA
(m16n8k16, FP32 accumulation) and folds bias addition plus activation-rounded
SwiGLU (matching silu_and_mul_with_activation_rounding) into the epilogue.
Dynamic M compilation covers all tile-group sizes with a single build per
(N, K, has_bias, device).
"""

from __future__ import annotations

import functools
from typing import Final

import msgspec
import torch

from sglang.kernels.ops.gemm.gb10_cute_fp8 import (
    SWIGLU_BLOCK,
    swiglu_interleave_order,
)


class _Fp16Variant(msgspec.Struct, frozen=True):
    tile_mnk: tuple[int, int, int]
    output_buffers: int
    stage_scales: bool
    along_m: bool
    mma_regs: int = 232
    load_regs: int = 40


# Tuned on GB10 (SM121) for MiniMax-H3 Video VAE ff.w1 (N=16384, K=2048).
_DEFAULT_VARIANT: Final = _Fp16Variant(
    tile_mnk=(256, 128, 32),
    output_buffers=2,
    stage_scales=True,
    along_m=True,
    mma_regs=232,
    load_regs=40,
)
_MIN_M: Final = 512
_COMPILED: Final[dict[tuple, object]] = {}


@functools.lru_cache(maxsize=1)
def _cutedsl_importable() -> bool:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    try:
        import cuda.bindings.driver  # noqa: F401
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
    except ImportError:
        return False
    return True


def _is_gb10_device(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and _cutedsl_importable()
        and torch.cuda.get_device_capability(device) == (12, 1)
    )


def swiglu_uninterleave(hidden: torch.Tensor) -> torch.Tensor:
    """Restore [gate | up] layout from SWIGLU_BLOCK-interleaved last dimension."""
    n = hidden.shape[-1]
    blocks = n // (2 * SWIGLU_BLOCK)
    return (
        hidden.view(*hidden.shape[:-1], blocks, 2, SWIGLU_BLOCK)
        .transpose(-3, -2)
        .reshape(*hidden.shape[:-1], n)
        .contiguous()
    )


def swiglu_uninterleave_rows(tensor: torch.Tensor) -> torch.Tensor:
    """Restore canonical [gate; up] row order along dim 0 (for 1D bias or 2D [N, K] weight)."""
    n = tensor.shape[0]
    blocks = n // (2 * SWIGLU_BLOCK)
    return (
        tensor.view(blocks, 2, SWIGLU_BLOCK, *tensor.shape[1:])
        .transpose(0, 1)
        .reshape(tensor.shape)
        .contiguous()
    )


def _validate_operands(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> str | None:
    if torch.compiler.is_compiling():
        return "torch.compile active"
    if a.ndim != 2 or weight.ndim != 2:
        return f"expected 2D a and weight, got {a.ndim}D and {weight.ndim}D"
    if not _is_gb10_device(a.device):
        return f"requires GB10 SM121 CUDA with CuTeDSL, got {a.device}"
    m, k = a.shape
    n, wk = weight.shape
    if m <= 0 or k <= 0 or n <= 0 or wk != k:
        return f"incompatible shapes a={tuple(a.shape)}, weight={tuple(weight.shape)}"
    if k % 64 != 0 or n % (2 * SWIGLU_BLOCK) != 0:
        return f"K ({k}) must be divisible by 64 and N ({n}) by {2 * SWIGLU_BLOCK}"
    if a.dtype != torch.float16 or weight.dtype != torch.float16:
        return f"requires float16 operands, got {a.dtype} and {weight.dtype}"
    if weight.device != a.device:
        return "weight and a must be on the same device"
    if not a.is_contiguous() or not weight.is_contiguous():
        return "a and weight must be contiguous"
    if a.data_ptr() % 16 != 0 or weight.data_ptr() % 16 != 0:
        return "a and weight must be 16-byte aligned"
    if bias is not None:
        if (
            bias.ndim != 1
            or bias.shape[0] != n
            or bias.dtype != torch.float16
            or bias.device != a.device
            or not bias.is_contiguous()
        ):
            return f"invalid bias tensor: shape={tuple(bias.shape)}, dtype={bias.dtype}, device={bias.device}"
    return None


def _compile(
    a,
    b,
    c,
    raw,
    sa,
    sb,
    valid_m,
    variant: _Fp16Variant,
    sm_count: int,
    stream,
    *,
    has_bias: bool,
) -> object:
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.gemm.gb10_cute_fp8_kernel import Sm120RowwiseGemmKernel

    kernel = Sm120RowwiseGemmKernel(
        cutlass.Float32,
        variant.tile_mnk,
        variant.output_buffers,
        False,
        False,
        False,
        True,
        8,
        8,
        True,
        True,
        1,
        4,
        True,
        False,
        mma_register_requirement=variant.mma_regs,
        load_register_requirement=variant.load_regs,
        dedup_scale_loads=True,
        epilogue_tile_n=32,
        defer_epilogue_drain=False,
        output_warp=True,
        physical_a_copy=False,
        b_cache_evict_last=False,
        reuse_column_scales=False,
        specialize_output_state=True,
        swizzle_along_m=variant.along_m,
        prefetch_scales=False,
        stage_scales=variant.stage_scales and has_bias,
        fp16_bias_swiglu=True,
        has_bias=has_bias,
    )
    return cute.compile(kernel, a, b, c, raw, sa, sb, valid_m, sm_count, stream)


def eligible(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> bool:
    """Return True when FP16 GEMM + bias + rounded SwiGLU should run on GB10 CuTeDSL."""
    return (
        a.ndim == 2
        and a.shape[0] >= _MIN_M
        and _validate_operands(a, weight, bias) is None
    )


def fp16_cute_mm_swiglu(
    a: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    variant: _Fp16Variant = _DEFAULT_VARIANT,
) -> torch.Tensor:
    """Compute FP16 rounded SwiGLU(a @ weight.T + bias) with weight/bias in swiglu_interleave_order."""
    err = _validate_operands(a, weight, bias)
    if err is not None:
        raise ValueError(f"fp16_cute_mm_swiglu: {err}")

    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    a = a.detach()
    weight = weight.detach()
    bias = bias.detach() if bias is not None else None
    m, k = a.shape
    n = weight.shape[0]
    dev_idx = a.device.index if a.device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(a.device):
        c = torch.empty((m, n // 2), dtype=torch.float16, device=a.device)
        cute_a = from_dlpack(a.unsqueeze(-1), assumed_align=16).mark_compact_shape_dynamic(
            mode=0, stride_order=(2, 0, 1), divisibility=1
        )
        cute_b = from_dlpack(weight.unsqueeze(-1), assumed_align=16)
        cute_c = from_dlpack(c.unsqueeze(-1), assumed_align=16).mark_compact_shape_dynamic(
            mode=0, stride_order=(2, 0, 1), divisibility=1
        )
        has_bias = bias is not None
        dummy_raw = from_dlpack(
            torch.empty((1, 1), dtype=torch.float32, device=a.device), assumed_align=4
        )
        dummy_sa = from_dlpack(
            torch.empty((1,), dtype=torch.float32, device=a.device), assumed_align=4
        )
        sb_tensor = (
            bias
            if bias is not None
            else torch.empty((1,), dtype=torch.float16, device=a.device)
        )
        cute_sb = from_dlpack(sb_tensor.reshape(-1), assumed_align=2)
        valid_m = cutlass.Int32(0)
        stream = cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream)
        key = ("fp16_swiglu", n, k, has_bias, dev_idx, variant)
        compiled = _COMPILED.get(key)
        if compiled is None:
            sm_count = torch.cuda.get_device_properties(a.device).multi_processor_count
            compiled = _COMPILED[key] = _compile(
                cute_a,
                cute_b,
                cute_c,
                dummy_raw,
                dummy_sa,
                cute_sb,
                valid_m,
                variant,
                sm_count,
                stream,
                has_bias=has_bias,
            )
        compiled(cute_a, cute_b, cute_c, dummy_raw, dummy_sa, cute_sb, valid_m, stream)
    return c


__all__ = [
    "SWIGLU_BLOCK",
    "eligible",
    "fp16_cute_mm_swiglu",
    "swiglu_interleave_order",
    "swiglu_uninterleave",
    "swiglu_uninterleave_rows",
]
