# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GB10 CuTeDSL sub-block sparse routing kernels (score, topk, score_topk)."""

from __future__ import annotations

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
    gb10_cute_routing,
    kernels,
)


def test_eligibility_guards_reject_unsupported_shapes_and_dtypes():
    qp = torch.empty((1, 64, 128), dtype=torch.bfloat16)
    kp = torch.empty((1, 64, 128), dtype=torch.bfloat16)
    out = torch.empty((1, 16, 16), dtype=torch.float32)
    scores2d = torch.empty((16, 64), dtype=torch.float32)
    # CPU tensors must always be rejected
    assert not gb10_cute_routing.can_use_cute_score(qp, kp, out, n_k=4, n_q=4)
    assert not gb10_cute_routing.can_use_cute_topk(scores2d)
    assert not gb10_cute_routing.can_use_cute_score_topk(
        qp, kp, n_k=4, n_q=4, g_cols=16
    )
    # Unsupported grouping or oversized G must be rejected
    assert not gb10_cute_routing.can_use_cute_score(qp, kp, out, n_k=2, n_q=4)
    assert not gb10_cute_routing.can_use_cute_topk(
        torch.empty((16, gb10_cute_routing._MAX_TOPK_G + 1), dtype=torch.float32)
    )
    assert not gb10_cute_routing.can_use_cute_score_topk(
        qp, kp, n_k=4, n_q=4, g_cols=gb10_cute_routing._MAX_FUSED_SCORE_TOPK_G + 1
    )


def _check_topk_recall(pred: torch.Tensor, ref_scores: torch.Tensor, topk: int) -> float:
    gk = ref_scores.shape[-1]
    _, exact = torch.topk(ref_scores, topk, dim=-1)
    p = pred.reshape(-1, topk).long()
    r = exact.reshape(-1, topk).long()
    rows = p.shape[0]
    mp = torch.zeros(rows, gk, dtype=torch.bool, device=pred.device)
    mr = torch.zeros(rows, gk, dtype=torch.bool, device=pred.device)
    mp.scatter_(1, p, True)
    mr.scatter_(1, r, True)
    assert (mp.sum(dim=1) == topk).all()
    return (mp & mr).sum().item() / (rows * topk)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM12x (GB10) CUDA device",
)
@pytest.mark.parametrize("num_heads", [1, 7])
def test_cute_score_topk_and_fused_match_triton_on_sm12x(num_heads):
    device = torch.device("cuda")
    m_valid = n_valid = 501
    M = ((m_valid + 3) // 4) * 4
    N = ((n_valid + 3) // 4) * 4
    gq, gk = M // 4, N // 4
    topk = 32

    torch.manual_seed(42 + num_heads)
    qp = torch.randn((num_heads, M, 128), dtype=torch.bfloat16, device=device) * 0.2
    kp = torch.randn((num_heads, N, 128), dtype=torch.bfloat16, device=device) * 0.2

    # Reference Triton _score_kernel
    ref = torch.empty((num_heads, gq, gk), dtype=torch.float32, device=device)
    grid = (
        (M + kernels.BLK_M - 1) // kernels.BLK_M,
        (N + kernels.BLK_N - 1) // kernels.BLK_N,
        num_heads,
    )
    kernels._score_kernel[grid](
        qp, kp, ref,
        qp.stride(1), qp.stride(0),
        kp.stride(1), kp.stride(0),
        ref.stride(1), ref.stride(2), ref.stride(0),
        M, m_valid, n_valid, gk, gq,
        BLK_M=kernels.BLK_M, BLK_N=kernels.BLK_N, NK=4, NQR=4, D=128,
        num_warps=4, num_stages=3,
    )

    # 1. cute_score (via fused_scores)
    out = torch.empty_like(ref)
    kernels.fused_scores(
        qp, kp, out, n_k=4, n_valid=n_valid, n_q=4, m_valid=m_valid
    )
    assert (out - ref).abs().max().item() < 1e-5

    # 2. cute_topk (via fused_topk)
    idx_topk = kernels.fused_topk(out.reshape(-1, gk), topk).view(num_heads, gq, topk)
    assert idx_topk.dtype == torch.int32
    assert _check_topk_recall(idx_topk, ref, topk) > 0.995

    # 3. cute_score_topk (via fused_score_topk)
    idx_fused = kernels.fused_score_topk(
        qp, kp, topk, n_k=4, n_valid=n_valid, n_q=4, m_valid=m_valid
    )
    assert idx_fused.shape == (num_heads, gq, topk) and idx_fused.dtype == torch.int32
    assert _check_topk_recall(idx_fused, ref, topk) > 0.995


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM12x (GB10) CUDA device",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape_k", [(3, 591, 152), (5, 1181, 296), (1, 13, 4)])
def test_cute_topk_ldg128_unaligned_tail_and_dtypes(dtype, shape_k):
    rows, g_cols, topk = shape_k
    torch.manual_seed(7 + rows + g_cols)
    scores = torch.randn((rows, g_cols), dtype=dtype, device="cuda")
    assert gb10_cute_routing.can_use_cute_topk(scores)
    idx = kernels.fused_topk(scores, topk)
    assert idx.shape == (rows, topk) and idx.dtype == torch.int32
    assert _check_topk_recall(idx, scores.float(), topk) > 0.995
