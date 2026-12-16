"""Producer-fused dynamic per-token E4M3 quantization for the DiT FP8 linears.

The unfused chain writes a BF16 activation, then ``sglang_per_token_quant_fp8`` (the JIT
``per_token_quant_fp8_warp_kernel``, jit/csrc/gemm/per_token_quant_fp8.cuh, built with precise math everywhere but
SM90) reads it back to produce ``(e4m3 rows, fp32 scale per row)``. These kernels do the quantization in the
producer's own pass, on the BF16-rounded values the producer would have written, with the same arithmetic:

* ``scale = amax / 448`` and ``inv = 1 / scale`` (0 for a zero row): IEEE divisions (``div.rn``).
* ``q = cvt.rn.satfinite.e4m3(max(min(x * inv, 448), -448))``.

so the outputs are byte-identical to the unfused chain (``test_token_fp8_fusion.py``). One exception, by design: an
all-zero row gives scale 0 and zero bytes, as the warp kernel does; below 2 * 8 * SMs rows the unfused chain runs
``per_token_quant_fp8_cta_kernel``, which has no scale == 0 guard and writes 448 (0x7e) bytes for such a row (they
dequantize to 0 all the same). H3's per-rank token counts (4728) are on the warp path.

* ``rmsnorm_indexed_scale_shift_fp8``: ``rmsnorm(x) * (1 + scale[idx]) + shift[idx]`` (the
  ``rmsnorm_indexed_scale_shift`` kernel's math), optionally also storing the BF16 rows.
* ``silu_mul_fp8``: SwiGLU with activation rounding (``silu_and_mul_with_activation_rounding``: the SiLU output is
  rounded to BF16 before the multiply), BF16 product rows quantized; the BF16 rows are never written.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.kernels.numerics import round_bf16_to_fp32

FP8_MAX = 448.0


@triton.jit
def _token_scale_inv(amax):
    """(scale, inverse) of a row amax exactly as the JIT per-token quantizer computes them (precise math)."""
    scale = tl.math.div_rn(amax, 448.0)
    inv = tl.where(scale == 0.0, 0.0, tl.math.div_rn(1.0, tl.where(scale == 0.0, 1.0, scale)))
    return scale, inv


@triton.jit
def _quantize_row(values_bf16, mask):
    """values_bf16: one row (BF16, masked lanes ignored) -> (e4m3 row, fp32 scale)."""
    v = values_bf16.to(tl.float32)
    amax = tl.max(tl.where(mask, tl.abs(v), 0.0), axis=0)
    scale, inv = _token_scale_inv(amax)
    q = tl.maximum(tl.minimum(v * inv, 448.0), -448.0).to(tl.float8e4nv)
    return q, scale


@triton.jit
def _rmsnorm_indexed_scale_shift_fp8_kernel(
    y_ptr,
    q_ptr,
    s_ptr,
    x_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
    STORE_Y: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # Contiguity capped at 8 (one 16-byte BF16 vector): left alone, Triton coalesces the 1-byte e4m3 store at 16 per
    # thread and lays the whole row out that way, which reorders the fp32 sum of squares against the unfused kernel
    # (8 per thread, set by its BF16 loads/stores) and moves rstd by an ulp on some rows (5376-wide rows: 177 of
    # 4728 BF16 rows differed). Same layout -> same reduction tree -> same bits.
    cols = tl.max_contiguous(tl.arange(0, BLOCK_SIZE_DIM), 8)
    mask = cols < DIM
    mod_ptr = tl.load(idx_ptr + row * idx_stride) * mod_row_stride + cols

    # Same expression as _rmsnorm_indexed_scale_shift_kernel (rmsnorm_scale_shift_triton.py).
    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    scale = tl.load(scale_ptr + mod_ptr, mask=mask).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask).to(tl.float32)
    y = (x * rstd * w) * (1.0 + scale) + shift
    yb = y.to(tl.bfloat16)
    if STORE_Y:
        tl.store(y_ptr + row * DIM + cols, yb, mask=mask)
    q, s = _quantize_row(yb, mask)
    tl.store(q_ptr + row * DIM + cols, q, mask=mask)
    tl.store(s_ptr + row, s)


@triton.jit
def _gate_rmsnorm_indexed_scale_shift_fp8_kernel(
    r_ptr,
    q_ptr,
    s_ptr,
    x_ptr,
    g_ptr,
    o_ptr,
    w_ptr,
    scale_ptr,
    shift_ptr,
    idx_ptr,
    gate_row_stride,
    mod_row_stride,
    idx_stride,
    DIM: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # The layout of _rmsnorm_indexed_scale_shift_fp8_kernel (8 contiguous per thread), so the sum of squares
    # reduces in the same order.
    cols = tl.max_contiguous(tl.arange(0, BLOCK_SIZE_DIM), 8)
    mask = cols < DIM
    index = tl.load(idx_ptr + row * idx_stride)

    # _indexed_gate_bf16_kernel: residual + bf16(gate[idx] * other), stored as BF16.
    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(g_ptr + index * gate_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    other = tl.load(o_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    xb = (x + round_bf16_to_fp32(gate * other)).to(tl.bfloat16)
    tl.store(r_ptr + row * DIM + cols, xb, mask=mask)

    # _rmsnorm_indexed_scale_shift_fp8_kernel on the stored rows.
    xn = xb.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(xn * xn, axis=0) / DIM + EPS)
    w = tl.load(w_ptr + cols, mask=mask).to(tl.float32)
    mod_ptr = index * mod_row_stride + cols
    scale = tl.load(scale_ptr + mod_ptr, mask=mask).to(tl.float32)
    shift = tl.load(shift_ptr + mod_ptr, mask=mask).to(tl.float32)
    y = (xn * rstd * w) * (1.0 + scale) + shift
    q, s = _quantize_row(y.to(tl.bfloat16), mask)
    tl.store(q_ptr + row * DIM + cols, q, mask=mask)
    tl.store(s_ptr + row, s)


@triton.jit
def _silu_mul_fp8_kernel(q_ptr, s_ptr, x_ptr, HIDDEN: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    gate = tl.load(x_ptr + row * (2 * HIDDEN) + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_ptr + row * (2 * HIDDEN) + HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    # activation.cuh, kRoundActivation (fast_math=False): bf16(g / (1 + expf(-g))), then bf16(f32(act) * up).
    act = tl.math.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(tl.bfloat16)
    prod = (act.to(tl.float32) * up).to(tl.bfloat16)
    q, s = _quantize_row(prod, mask)
    tl.store(q_ptr + row * HIDDEN + cols, q, mask=mask)
    tl.store(s_ptr + row, s)


@triton.jit
def _quantize_rows_by_partials_kernel(
    q_ptr, s_ptr, x_ptr, p_ptr, P_COLS: tl.constexpr, P_BLOCK: tl.constexpr, HIDDEN: tl.constexpr, BLOCK: tl.constexpr
):
    """_quantize_row on BF16 rows whose abs-max is the max of the row's partials (computed by the producer)."""
    row = tl.program_id(0).to(tl.int64)
    pc = tl.arange(0, P_BLOCK)
    amax = tl.max(tl.load(p_ptr + row * P_COLS + pc, mask=pc < P_COLS, other=0.0), axis=0)
    scale, inv = _token_scale_inv(amax)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    v = tl.load(x_ptr + row * HIDDEN + cols, mask=mask, other=0.0).to(tl.float32)
    q = tl.maximum(tl.minimum(v * inv, 448.0), -448.0).to(tl.float8e4nv)
    tl.store(q_ptr + row * HIDDEN + cols, q, mask=mask)
    tl.store(s_ptr + row, scale)


def can_use_rmsnorm_indexed_scale_shift_fp8(x, weight, shift, scale, indices) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and x.is_contiguous()
        and x.dtype == torch.bfloat16
        and x.numel() > 0
        and weight.is_cuda
        and weight.dim() == 1
        and weight.numel() == x.shape[1]
        and shift.dim() == scale.dim() == 2
        and shift.shape == scale.shape
        and shift.shape[1] == x.shape[1]
        and shift.stride(0) == scale.stride(0)
        and shift.stride(1) == scale.stride(1) == 1
        and indices.dim() == 1
        and indices.numel() == x.shape[0]
        and not indices.dtype.is_floating_point
    )


def rmsnorm_indexed_scale_shift_fp8(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
    *,
    keep_bf16: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """(bf16 rows or None, e4m3 rows [T, D], fp32 per-row scales [T, 1]) of rmsnorm_indexed_scale_shift."""
    rows, dim = x.shape
    y = torch.empty_like(x) if keep_bf16 else None
    q = torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    with torch.get_device_module().device(x.device):
        _rmsnorm_indexed_scale_shift_fp8_kernel[(rows,)](
            y if keep_bf16 else q,
            q,
            s,
            x,
            weight,
            scale,
            shift,
            indices,
            scale.stride(0),
            indices.stride(0),
            DIM=dim,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(dim),
            STORE_Y=keep_bf16,
            num_warps=8,
        )
    return y, q, s


def can_use_gate_rmsnorm_indexed_scale_shift_fp8(
    x, gate, other, weight, shift, scale, gate_indices, mod_indices
) -> bool:
    return (
        can_use_rmsnorm_indexed_scale_shift_fp8(x, weight, shift, scale, mod_indices)
        and gate_indices is mod_indices
        and other.is_cuda
        and other.dtype == torch.bfloat16
        and other.shape == x.shape
        and other.is_contiguous()
        and gate.is_cuda
        and gate.dtype == torch.bfloat16
        and gate.dim() == 2
        and gate.shape[1] == x.shape[1]
        and gate.stride(1) == 1
    )


def gate_rmsnorm_indexed_scale_shift_fp8(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
    *,
    out: torch.Tensor | None = None,
    q_out: torch.Tensor | None = None,
    s_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The indexed gated residual ``x + bf16(gate[idx] * other)`` (BF16, written to ``out``, which may be ``x``)
    and rmsnorm_indexed_scale_shift_fp8 of it, in one pass: (residual rows, e4m3 rows, fp32 per-row scales).
    Byte-identical to indexed_gate_bf16 followed by rmsnorm_indexed_scale_shift_fp8(keep_bf16=False).
    ``q_out`` ([rows, dim] e4m3) and ``s_out`` ([rows, 1] fp32), contiguous, receive the quantized rows instead of
    new tensors, e.g. row slices of one buffer filled by several calls."""
    rows, dim = x.shape
    r = torch.empty_like(x) if out is None else out
    if q_out is None:
        q = torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device=x.device)
    else:
        if (
            q_out.shape != (rows, dim)
            or q_out.dtype != torch.float8_e4m3fn
            or not q_out.is_contiguous()
        ):
            raise ValueError(
                f"q_out must be a contiguous [{rows}, {dim}] float8_e4m3fn tensor"
            )
        q = q_out
    if s_out is None:
        s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    else:
        if (
            s_out.shape != (rows, 1)
            or s_out.dtype != torch.float32
            or not s_out.is_contiguous()
        ):
            raise ValueError(
                f"s_out must be a contiguous [{rows}, 1] float32 tensor"
            )
        s = s_out
    with torch.get_device_module().device(x.device):
        _gate_rmsnorm_indexed_scale_shift_fp8_kernel[(rows,)](
            r,
            q,
            s,
            x,
            gate,
            other,
            weight,
            scale,
            shift,
            indices,
            gate.stride(0),
            scale.stride(0),
            indices.stride(0),
            DIM=dim,
            EPS=eps,
            BLOCK_SIZE_DIM=triton.next_power_of_2(dim),
            num_warps=8,
        )
    return r, q, s


def can_use_silu_mul_fp8(hidden: torch.Tensor) -> bool:
    return (
        hidden.is_cuda
        and hidden.dim() == 2
        and hidden.dtype == torch.bfloat16
        and hidden.is_contiguous()
        and hidden.shape[-1] % 2 == 0
        and hidden.numel() > 0
    )


def silu_mul_fp8(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """hidden [T, 2F] BF16 ([gate | up]) -> (e4m3 [T, F], fp32 scales [T, 1]) of the rounded SwiGLU rows."""
    rows, width = hidden.shape
    half = width // 2
    q = torch.empty((rows, half), dtype=torch.float8_e4m3fn, device=hidden.device)
    s = torch.empty((rows, 1), dtype=torch.float32, device=hidden.device)
    block = triton.next_power_of_2(half)
    with torch.get_device_module().device(hidden.device):
        _silu_mul_fp8_kernel[(rows,)](q, s, hidden, HIDDEN=half, BLOCK=block, num_warps=16 if block >= 8192 else 8)
    return q, s


def quantize_rows_by_partials_fp8(
    rows_bf16: torch.Tensor, partials: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """rows_bf16 [T, F] BF16 and partials [T, P] FP32 with max over a row's partials = that row's abs-max (e.g.
    fp8_cute_mm_swiglu's) -> (e4m3 [T, F], fp32 scales [T, 1]): silu_mul_fp8's quantization of the same rows."""
    rows, hidden = rows_bf16.shape
    q = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device=rows_bf16.device)
    s = torch.empty((rows, 1), dtype=torch.float32, device=rows_bf16.device)
    block = triton.next_power_of_2(hidden)
    with torch.get_device_module().device(rows_bf16.device):
        _quantize_rows_by_partials_kernel[(rows,)](
            q, s, rows_bf16, partials, P_COLS=partials.shape[1], P_BLOCK=triton.next_power_of_2(partials.shape[1]),
            HIDDEN=hidden, BLOCK=block, num_warps=16 if block >= 8192 else 8,
        )
    return q, s


__all__ = [
    "can_use_gate_rmsnorm_indexed_scale_shift_fp8",
    "gate_rmsnorm_indexed_scale_shift_fp8",
    "can_use_rmsnorm_indexed_scale_shift_fp8",
    "can_use_silu_mul_fp8",
    "quantize_rows_by_partials_fp8",
    "rmsnorm_indexed_scale_shift_fp8",
    "silu_mul_fp8",
]
