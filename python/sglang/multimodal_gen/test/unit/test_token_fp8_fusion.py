"""Producer-fused per-token E4M3 quantization is byte-identical to the unfused chain (sm_12x).

The unfused chain is what the H3 DiT runs today: the BF16 producer (``rmsnorm_indexed_scale_shift`` or
``silu_and_mul_with_activation_rounding``), then ``sglang_per_token_quant_fp8``. The fused kernels
(``sglang/kernels/ops/quantization/token_fp8_fused.py``) must produce the same e4m3 bytes and the same fp32 scales,
including rows that are all zero, rows with a single large outlier, and H3's shapes (5376-wide norm rows, 14336-wide
SwiGLU rows); then the FP8 linear given the pre-quantized tuple must return the same output as given the BF16 rows.
"""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 12,
    reason="needs an sm_12x GPU (the JIT reference quantizer uses fast math on SM90)",
)


def _reference_quant(rows: torch.Tensor):
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    return sglang_per_token_quant_fp8(rows.contiguous())


def _rows(t: int, d: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(t, d, device="cuda", generator=g) * torch.logspace(-2, 1.5, t, device="cuda")[:, None]
    x[0].zero_()
    x[1, 7] = 3000.0
    return x.bfloat16()


def _bitwise(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.view(torch.uint8) if a.dtype == torch.float8_e4m3fn else a,
                                              b.view(torch.uint8) if b.dtype == torch.float8_e4m3fn else b)


def _assert_same_quant(q, s, ref_q, ref_s):
    """Byte-identical to the reference on every nonzero row; all-zero rows give scale 0 and zero bytes.

    Below 2 * 8 * SMs rows the reference runs per_token_quant_fp8_cta_kernel, which has no scale == 0 guard
    (1 / 0 = inf, 0 * inf = NaN, clamped to 448), so its bytes for an all-zero row are not meaningful; they
    dequantize to 0 either way. The warp kernel (H3's 4728-row shards) writes zeros, as the fused kernels do.
    """
    zero = (ref_s == 0).flatten()
    assert torch.equal(s, ref_s)
    assert _bitwise(q[~zero], ref_q[~zero])
    assert not q[zero].view(torch.uint8).any()


@pytest.mark.parametrize("rows,dim", [(4728, 5376), (333, 5376), (64, 1536)])
@pytest.mark.parametrize("keep_bf16", [True, False])
def test_rmsnorm_indexed_scale_shift_fp8_matches_unfused(rows, dim, keep_bf16):
    from sglang.kernels.ops.diffusion.norm.rmsnorm_scale_shift_triton import rmsnorm_indexed_scale_shift
    from sglang.kernels.ops.quantization.token_fp8_fused import rmsnorm_indexed_scale_shift_fp8

    x = _rows(rows, dim, 1)
    w = (torch.rand(dim, device="cuda") + 0.5).bfloat16()
    mods = 6
    shift = (torch.randn(mods, dim, device="cuda") * 0.3).bfloat16()
    scale = (torch.randn(mods, dim, device="cuda") * 0.3).bfloat16()
    idx = torch.randint(0, mods, (rows,), device="cuda", dtype=torch.int64)
    eps = 1e-6
    ref = rmsnorm_indexed_scale_shift(x, w, shift, scale, idx, eps)
    ref_q, ref_s = _reference_quant(ref)
    y, q, s = rmsnorm_indexed_scale_shift_fp8(x, w, shift, scale, idx, eps, keep_bf16=keep_bf16)
    if keep_bf16:
        assert torch.equal(y, ref)
    else:
        assert y is None
    _assert_same_quant(q, s, ref_q, ref_s)


@pytest.mark.parametrize("rows,hidden", [(4728, 14336), (333, 14336), (64, 2048)])
def test_silu_mul_fp8_matches_unfused(rows, hidden):
    from sglang.kernels.ops.activation.activation import silu_and_mul_with_activation_rounding
    from sglang.kernels.ops.quantization.token_fp8_fused import silu_mul_fp8

    h = _rows(rows, 2 * hidden, 2)
    ref = silu_and_mul_with_activation_rounding(h)
    ref_q, ref_s = _reference_quant(ref)
    q, s = silu_mul_fp8(h)
    _assert_same_quant(q, s, ref_q, ref_s)


@pytest.mark.parametrize("rows,k,n", [(4728, 5376, 1024), (300, 14336, 512)])
def test_prequantized_rows_give_the_same_linear_output(rows, k, n):
    """apply_fp8_linear on (e4m3 rows, row scales) == on the BF16 rows it would quantize itself (same GEMM path)."""
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear, cutlass_fp8_supported

    x = _rows(rows, k, 3)
    w = torch.randn(n, k, device="cuda")
    w_scale = w.abs().amax(dim=1, keepdim=True) / 448.0
    weight = (w / w_scale).to(torch.float8_e4m3fn).t()
    cutlass = cutlass_fp8_supported()
    ref = apply_fp8_linear(x, weight, w_scale, cutlass_fp8_supported=cutlass, use_per_token_if_dynamic=False)
    q, s = sglang_per_token_quant_fp8(x)
    out = apply_fp8_linear(q, weight, w_scale, input_scale=s, cutlass_fp8_supported=cutlass,
                           use_per_token_if_dynamic=False, pre_quant_output_dtype=torch.bfloat16)
    assert out.dtype == ref.dtype and torch.equal(out, ref)


@pytest.mark.parametrize("rows,split", [(4736, 3712), (333, 128)])
def test_gate_rmsnorm_fp8_row_batches_into_given_buffers(rows, split):
    """Two row batches writing into caller-provided slices match one full call byte for byte."""
    from sglang.kernels.ops.quantization.token_fp8_fused import (
        gate_rmsnorm_indexed_scale_shift_fp8,
    )

    dim, mods, eps = 5376, 6, 1e-6
    x = _rows(rows, dim, 2)
    other = _rows(rows, dim, 3)
    gate = (torch.randn(mods, dim, device="cuda") * 0.3).bfloat16()
    w = (torch.rand(dim, device="cuda") + 0.5).bfloat16()
    shift = (torch.randn(mods, dim, device="cuda") * 0.3).bfloat16()
    scale = (torch.randn(mods, dim, device="cuda") * 0.3).bfloat16()
    idx = torch.randint(0, mods, (rows,), device="cuda", dtype=torch.int64)
    r_ref, q_ref, s_ref = gate_rmsnorm_indexed_scale_shift_fp8(
        x, gate, other, w, shift, scale, idx, eps
    )
    r = torch.empty_like(x)
    q = torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device="cuda")
    s = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
    for a, b in ((0, split), (split, rows)):
        _, qa, sa = gate_rmsnorm_indexed_scale_shift_fp8(
            x[a:b],
            gate,
            other[a:b],
            w,
            shift,
            scale,
            idx[a:b],
            eps,
            out=r[a:b],
            q_out=q[a:b],
            s_out=s[a:b],
        )
        assert qa.data_ptr() == q[a:b].data_ptr() and sa.data_ptr() == s[a:b].data_ptr()
    assert torch.equal(r, r_ref) and _bitwise(q, q_ref) and torch.equal(s, s_ref)
    with pytest.raises(ValueError):
        gate_rmsnorm_indexed_scale_shift_fp8(
            x, gate, other, w, shift, scale, idx, eps, q_out=q[:split]
        )


def _sm121() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 1)


@pytest.mark.skipif(not _sm121(), reason="requires GB10 (SM121)")
def test_fp8_cute_mm_head_scaled_matches_fp32_reference():
    """fp8_cute_mm_head_scaled matches FP32 per-head block-scaled emulation within BF16 rounding."""
    from sglang.kernels.ops.gemm.gb10_cute_fp8 import (
        HEAD_K,
        HEAD_ROWS,
        fp8_cute_mm_head_scaled,
    )

    m, k, n = 1024, 7168, 5376
    heads = k // HEAD_K
    blocks = -(-m // HEAD_ROWS)
    gen = torch.Generator(device="cuda").manual_seed(17)
    a = (torch.randn((m, k), device="cuda", generator=gen) * 1.2).to(
        torch.float8_e4m3fn
    )
    b = (
        (torch.randn((n, k), device="cuda", generator=gen) * 0.8)
        .to(torch.float8_e4m3fn)
        .t()
    )
    head_scale = (torch.rand((heads, blocks), device="cuda", generator=gen) + 0.2).float()
    sb = (torch.rand((n,), device="cuda", generator=gen) + 0.2).float()

    got = fp8_cute_mm_head_scaled(a, b, head_scale, sb)
    assert got.shape == (m, n) and got.dtype == torch.bfloat16

    a_scaled = a.float().view(m, heads, HEAD_K)
    row_blocks = torch.arange(m, device="cuda") // HEAD_ROWS
    a_scaled = a_scaled * head_scale[:, row_blocks].t().unsqueeze(-1)
    ref = ((a_scaled.reshape(m, k) @ b.float()) * sb[None, :]).to(torch.bfloat16)
    rel = (got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    assert rel.item() < 3e-3

    with pytest.raises(ValueError):
        fp8_cute_mm_head_scaled(a, b, head_scale[:, :1], sb)


@pytest.mark.skipif(not _sm121(), reason="requires GB10 (SM121)")
def test_fp8_cute_mm_qkv_norm_rope_matches_unfused_reference():
    """fp8_cute_mm_qkv_norm_rope matches fp8_cute_mm + QK-RMSNorm/RoPE and produces exact K/V partials."""
    from sglang.kernels.ops.diffusion import fused_inplace_qknorm_rope
    from sglang.kernels.ops.gemm.gb10_cute_fp8 import (
        fp8_cute_mm,
        fp8_cute_mm_qkv_norm_rope,
    )

    m, k, heads, head_dim = 1024, 5376, 56, 128
    n = 3 * heads * head_dim
    eps = 1e-6
    gen = torch.Generator(device="cuda").manual_seed(23)
    a = (torch.randn((m, k), device="cuda", generator=gen) * 1.1).to(
        torch.float8_e4m3fn
    )
    b = (
        (torch.randn((n, k), device="cuda", generator=gen) * 0.7)
        .to(torch.float8_e4m3fn)
        .t()
    )
    sa = (torch.rand((m,), device="cuda", generator=gen) + 0.2).float()
    sb = (torch.rand((n,), device="cuda", generator=gen) + 0.2).float()
    q_w = (torch.rand((head_dim,), device="cuda", generator=gen) + 0.5).bfloat16()
    k_w = (torch.rand((head_dim,), device="cuda", generator=gen) + 0.5).bfloat16()
    norm_weights = torch.stack([q_w.float(), k_w.float()]).contiguous()
    theta = torch.randn((m, 48), device="cuda", generator=gen)
    cos = torch.cos(theta).float().contiguous()
    sin = torch.sin(theta).float().contiguous()
    cos_sin_cache = torch.cat([cos, sin], dim=-1).contiguous()
    positions = torch.arange(m, device="cuda", dtype=torch.int64)

    qkv, partials, _ = fp8_cute_mm_qkv_norm_rope(
        a,
        b,
        sa,
        sb,
        norm_weights=norm_weights,
        cos=cos,
        sin=sin,
        heads=heads,
        eps=eps,
    )
    ref = fp8_cute_mm(a, b, sa, sb)
    rq, rk, rv = ref.split(heads * head_dim, dim=-1)
    rq_v = rq.view(m, heads, head_dim).clone()
    rk_v = rk.view(m, heads, head_dim).clone()
    fused_inplace_qknorm_rope(
        rq_v,
        rk_v,
        q_w,
        k_w,
        cos_sin_cache,
        positions,
        is_neox=True,
        eps=eps,
        head_dim=head_dim,
        rope_dim=96,
        round_norm_before_rope=True,
    )
    gq, gk, gv = qkv.split(heads * head_dim, dim=-1)
    assert torch.equal(gv, rv)
    assert ((gq.float() - rq_v.reshape(m, -1).float()).abs().max().item()) < 0.15
    assert ((gk.float() - rk_v.reshape(m, -1).float()).abs().max().item()) < 0.15

    # Partials reduce over stored BF16 K/V values.
    k_sum = partials[:, :, 0].sum(dim=0)
    v_amax = partials[:, :, 1].amax(dim=0)
    ref_k_sum = gk.view(m, heads, head_dim).float().sum(dim=0)
    ref_v_amax = gv.view(m, heads, head_dim).float().abs().amax(dim=0)
    assert torch.allclose(k_sum, ref_k_sum, rtol=1e-4, atol=1e-3)
    assert torch.equal(v_amax, ref_v_amax)
