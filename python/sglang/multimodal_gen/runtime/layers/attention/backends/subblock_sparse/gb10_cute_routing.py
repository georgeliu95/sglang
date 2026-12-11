# SPDX-License-Identifier: Apache-2.0
"""CuTeDSL sub-block sparse routing kernels for GB10 (SM12x).

Exposes three standalone entry points with clear, distinct responsibilities:

- ``cute_score``: score-only kernel (Q-resident, K-TMA-pipelined BF16 MMA +
  single-stage 4x4 warp-register Log-Sum-Exp). Drop-in for Triton ``_score_kernel``.
- ``cute_topk``: top-k-only kernel (warp-per-row register-cached secant threshold
  search, zero SMEM / CTA barriers). Drop-in for Triton ``_topk_kernel``.
- ``cute_score_topk``: single-kernel fused score + top-k (FP32 SMEM row cache,
  zero intermediate score tensor allocation or DRAM round trips).
"""

from __future__ import annotations

from typing import Final

import torch

_MAX_TOPK_G: Final = 2048
_MAX_FUSED_SCORE_TOPK_G: Final = 1536
_COMPILED_SCORE: Final[dict[tuple, object]] = {}
_COMPILED_TOPK: Final[dict[tuple, object]] = {}
_COMPILED_SCORE_TOPK: Final[dict[tuple, object]] = {}
_CUTE_AVAILABLE: bool | None = None


def _has_cute() -> bool:
    global _CUTE_AVAILABLE
    if _CUTE_AVAILABLE is None:
        try:
            import cuda.bindings.driver  # noqa: F401
            import cutlass  # noqa: F401
            import cutlass.cute  # noqa: F401

            _CUTE_AVAILABLE = True
        except Exception:
            _CUTE_AVAILABLE = False
    return _CUTE_AVAILABLE


def can_use_cute_score(
    qp: torch.Tensor,
    kp: torch.Tensor,
    out: torch.Tensor,
    *,
    n_k: int,
    n_q: int,
) -> bool:
    """Eligibility for ``cute_score`` on SM12x (GB10)."""
    if (
        n_k != 4
        or n_q != 4
        or qp.ndim != 3
        or kp.ndim != 3
        or out.ndim != 3
        or qp.shape[2] != 128
        or kp.shape[2] != 128
        or qp.dtype != torch.bfloat16
        or kp.dtype != torch.bfloat16
        or out.dtype not in (torch.float32, torch.bfloat16)
        or not (qp.is_cuda and kp.is_cuda and out.is_cuda)
        or not (qp.is_contiguous() and kp.is_contiguous() and out.is_contiguous())
    ):
        return False
    major, _ = torch.cuda.get_device_capability(qp.device)
    return major == 12 and _has_cute()


def can_use_cute_topk(scores2d: torch.Tensor) -> bool:
    """Eligibility for standalone ``cute_topk`` on SM12x (GB10)."""
    if (
        scores2d.ndim != 2
        or scores2d.shape[1] <= 0
        or scores2d.shape[1] > _MAX_TOPK_G
        or scores2d.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or not scores2d.is_cuda
        or not scores2d.is_contiguous()
        or scores2d.data_ptr() % 16 != 0
        or scores2d.numel() * scores2d.element_size() < 16
    ):
        return False
    major, _ = torch.cuda.get_device_capability(scores2d.device)
    return major == 12 and _has_cute()


def can_use_cute_score_topk(
    qp: torch.Tensor,
    kp: torch.Tensor,
    *,
    n_k: int,
    n_q: int,
    g_cols: int,
) -> bool:
    """Eligibility for single-kernel ``cute_score_topk`` on SM12x (GB10)."""
    if (
        n_k != 4
        or n_q != 4
        or g_cols <= 0
        or g_cols > _MAX_FUSED_SCORE_TOPK_G
        or qp.ndim != 3
        or kp.ndim != 3
        or qp.shape[2] != 128
        or kp.shape[2] != 128
        or qp.dtype != torch.bfloat16
        or kp.dtype != torch.bfloat16
        or not (qp.is_cuda and kp.is_cuda)
        or not (qp.is_contiguous() and kp.is_contiguous())
    ):
        return False
    major, _ = torch.cuda.get_device_capability(qp.device)
    return major == 12 and _has_cute()


def _select_split_n(num_heads: int, n_tiles: int) -> int:
    if n_tiles < 8:
        return 1
    if num_heads == 1:
        return min(8, n_tiles)
    if num_heads <= 16:
        return min(4, n_tiles)
    return 1


def cute_score(
    qp: torch.Tensor,
    kp: torch.Tensor,
    out: torch.Tensor,
    *,
    n_k: int,
    n_valid: int,
    n_q: int,
    m_valid: int,
) -> torch.Tensor:
    """Score-only CuTeDSL kernel on SM12x (D=128, n_k=n_q=4)."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from .gb10_cute_routing_kernel import CuteScoreKernel

    if n_k != 4 or n_q != 4:
        raise ValueError(f"cute_score requires n_k=n_q=4, got ({n_k}, {n_q})")
    L, M, _ = qp.shape
    N = kp.shape[1]
    n_tiles = (N + 63) // 64
    split_n = _select_split_n(L, n_tiles)
    cute_out_dtype = cutlass.Float32 if out.dtype == torch.float32 else cutlass.BFloat16
    out_align = 4 if out.dtype == torch.float32 else 2

    cq = from_dlpack(qp.permute(1, 2, 0), assumed_align=16)
    ck = from_dlpack(kp.permute(1, 2, 0), assumed_align=16)
    co = from_dlpack(out.permute(1, 2, 0), assumed_align=out_align)
    stream = cuda.CUstream(torch.cuda.current_stream(qp.device).cuda_stream)

    key = (L, M, N, out.shape[1], out.shape[2], out.dtype, split_n, qp.device.index or 0)
    compiled = _COMPILED_SCORE.get(key)
    if compiled is None:
        kernel = CuteScoreKernel(split_n=split_n, out_dtype=cute_out_dtype)
        compiled = _COMPILED_SCORE[key] = cute.compile(
            kernel, cq, ck, co, int(m_valid), int(n_valid), stream
        )
    compiled(cq, ck, co, int(m_valid), int(n_valid), stream)
    return out


def cute_topk(
    scores2d: torch.Tensor,
    topk: int,
    *,
    iters: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Standalone warp-per-row CuTeDSL top-k kernel on SM12x (LDG.128 + ballot writes)."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from .gb10_cute_routing_kernel import CuteTopkKernel

    rows, g_cols = scores2d.shape
    if out is None:
        out = torch.empty((rows, topk), dtype=torch.int32, device=scores2d.device)

    elem_bytes = scores2d.element_size()
    vec = 16 // elem_bytes
    flat = scores2d.reshape(-1)
    n_vecs = flat.numel() // vec
    cf = from_dlpack(flat, assumed_align=16)
    co = from_dlpack(out, assumed_align=4)
    stream = cuda.CUstream(torch.cuda.current_stream(scores2d.device).cuda_stream)

    max_g = max(64, ((g_cols + 63) // 64) * 64)
    warps_per_cta = 2
    key = (scores2d.dtype, max_g, iters, warps_per_cta, scores2d.device.index or 0)
    compiled = _COMPILED_TOPK.get(key)
    if compiled is None:
        kernel = CuteTopkKernel(
            max_g=max_g, elem_bytes=elem_bytes, iters=iters, warps_per_cta=warps_per_cta
        )
        compiled = _COMPILED_TOPK[key] = cute.compile(
            kernel, cf, co, int(rows), int(g_cols), int(topk), int(n_vecs), stream
        )
    compiled(cf, co, int(rows), int(g_cols), int(topk), int(n_vecs), stream)
    return out


def cute_score_topk(
    qp: torch.Tensor,
    kp: torch.Tensor,
    topk: int,
    *,
    n_k: int,
    n_valid: int,
    n_q: int,
    m_valid: int,
    iters: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-kernel CuTeDSL fused score + top-k on SM12x (zero DRAM score traffic)."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from .gb10_cute_routing_kernel import CuteScoreTopkKernel

    if n_k != 4 or n_q != 4:
        raise ValueError(f"cute_score_topk requires n_k=n_q=4, got ({n_k}, {n_q})")
    L, M, _ = qp.shape
    N = kp.shape[1]
    mout = M // 4
    g_cols = N // 4
    if out is None:
        out = torch.empty((L, mout, topk), dtype=torch.int32, device=qp.device)

    cq = from_dlpack(qp.permute(1, 2, 0), assumed_align=16)
    ck = from_dlpack(kp.permute(1, 2, 0), assumed_align=16)
    ci = from_dlpack(out.permute(1, 2, 0), assumed_align=4)
    stream = cuda.CUstream(torch.cuda.current_stream(qp.device).cuda_stream)

    max_g = max(64, ((g_cols + 63) // 64) * 64)
    key = (L, M, N, mout, topk, max_g, iters, qp.device.index or 0)
    compiled = _COMPILED_SCORE_TOPK.get(key)
    if compiled is None:
        kernel = CuteScoreTopkKernel(max_g=max_g, iters=iters, bm=32, bn=32)
        compiled = _COMPILED_SCORE_TOPK[key] = cute.compile(
            kernel, cq, ck, ci, int(m_valid), int(n_valid), int(g_cols), int(topk), stream
        )
    compiled(cq, ck, ci, int(m_valid), int(n_valid), int(g_cols), int(topk), stream)
    return out
