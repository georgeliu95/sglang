# SPDX-License-Identifier: Apache-2.0
"""H3's padding rows reach the Ulysses Sage statistics as zeros (FlashInfer's used_sequence contract)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTArchConfig
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.layers.attention.backends import sage_ulysses_route
from sglang.multimodal_gen.runtime.models.dits import minimax_h3
from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
    MiniMaxH3Attention,
    _minimax_h3_attention_core_impl,
    _ulysses_padding_start,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)

SAGE_A2A = AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A


def _ulysses(world: int, rank: int):
    return patch.object(minimax_h3, "get_ulysses_ctx", return_value=(world, rank))


@pytest.mark.parametrize(
    "world, rank, rows, cu, expected",
    [
        # H3 768x1344 on 8 ranks: only the last shard holds the 123 padding rows.
        (8, 7, 4736, (0, 37765, 37888), 4613),
        (8, 6, 4736, (0, 37765, 37888), None),
        (8, 0, 4736, (0, 37765, 37888), None),
        # Padding longer than a shard: the last shard is all padding, the one before it partly.
        (4, 2, 100, (0, 250, 400), 50),
        (4, 3, 100, (0, 250, 400), 0),
        (4, 1, 100, (0, 250, 400), None),
        # No padding, or a layout that is not H3's live prefix + one padding document.
        (2, 1, 64, (0, 128, 128), None),
        (2, 1, 64, (0, 100, 120, 128), None),
        (2, 1, 64, (0, 100, 256), None),
        (2, 1, 64, None, None),
    ],
)
def test_padding_start(world, rank, rows, cu, expected):
    with _ulysses(world, rank):
        assert _ulysses_padding_start(rows, cu) == expected


def _attention_on_meta() -> MiniMaxH3Attention:
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    with torch.device("meta"):
        return MiniMaxH3Attention(MiniMaxH3DiTArchConfig(), None, prefix="blocks.0.attn")


@pytest.mark.parametrize("rank, zeroed_from", [(7, 8), (6, None)])
def test_epilogue_gets_zero_scales_for_padding_rows(rank, zeroed_from):
    attention = _attention_on_meta()
    rows = 16
    values = torch.zeros(rows, 8, dtype=torch.float8_e4m3fn)
    scales = torch.arange(1, rows + 1, dtype=torch.float32)[:, None]
    original = scales.clone()
    seen = {}

    def projection(x_prequant, rope_cache, *, k_extremes, live_rows=None):
        seen["values"], seen["scales"] = x_prequant
        seen["live_rows"] = live_rows
        qkv = torch.empty(rows, 3 * attention.local_inner_dim, device="meta")
        return qkv, ("k_sum", "v_amax", None)

    out = torch.empty(rows, attention.local_inner_dim, device="meta")
    with (
        _ulysses(8, rank),
        patch.object(MiniMaxH3Attention, "_qkv_epilogue_eligible", return_value=True),
        patch.object(MiniMaxH3Attention, "_qkv_norm_rope_projection", side_effect=projection),
        patch.object(MiniMaxH3Attention, "_attend", return_value=out) as attend,
    ):
        attention(
            torch.empty(rows, MiniMaxH3DiTArchConfig().hidden_size, device="meta"),
            x_prequant=(values, scales),
            rope_cache=("cos_sin", "positions"),
            cu_seqlens=torch.empty(3, dtype=torch.int32, device="meta"),
            cu_seqlens_host=(0, 120, 128),
            max_seqlen=120,
            ulysses_active=True,
        )

    assert seen["values"] is values
    assert seen["live_rows"] is None
    torch.testing.assert_close(scales, original, rtol=0, atol=0)  # the producer's tensor is not modified
    expected = original.clone()
    if zeroed_from is not None:
        expected[zeroed_from:] = 0
    else:
        assert seen["scales"] is scales
    torch.testing.assert_close(seen["scales"], expected, rtol=0, atol=0)
    assert attend.call_args.kwargs["kv_stats"] == ("k_sum", "v_amax", None)


class _AdmissionReached(Exception):
    pass


def _run_core(*, rank: int, backend, kv_stats=None):
    torch.manual_seed(0)
    q, k, v = (torch.randn(16, 2, 128, dtype=torch.bfloat16) + 1 for _ in range(3))
    before = [t.clone() for t in (q, k, v)]

    def admission(*args, **kwargs):
        raise _AdmissionReached

    attention = SimpleNamespace(_attention_backend_enum=backend)
    with (
        _ulysses(8, rank),
        patch.object(minimax_h3, "_minimax_h3_bind_attention_backend"),
        patch.object(minimax_h3, "_SPARK_RDMA_ATTENTION", True),
        patch.object(sage_ulysses_route, "check_v2g_route", side_effect=admission),
        pytest.raises(_AdmissionReached),
    ):
        _minimax_h3_attention_core_impl(
            attention, q, k, v,
            cu_seqlens=torch.tensor([0, 120, 128], dtype=torch.int32),
            cu_seqlens_host=(0, 120, 128),
            max_seqlen=120,
            ulysses_active=True,
            kv_stats=kv_stats,
        )
    return before, (q, k, v)


def test_core_zeroes_padding_rows_before_the_sage_exchange():
    before, after = _run_core(rank=7, backend=SAGE_A2A)
    for old, new in zip(before, after):
        torch.testing.assert_close(new[:8], old[:8], rtol=0, atol=0)
        assert not new[8:].any()


@pytest.mark.parametrize(
    "rank, backend, kv_stats",
    [
        (6, SAGE_A2A, None),  # no padding on this shard
        (7, SAGE_A2A, ("k_sum", "v_amax", None)),  # the epilogue already zeroed them
    ],
)
def test_core_leaves_rows_alone_otherwise(rank, backend, kv_stats):
    before, after = _run_core(rank=rank, backend=backend, kv_stats=kv_stats)
    for old, new in zip(before, after):
        torch.testing.assert_close(new, old, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1),
    reason="the QKV epilogue GEMM runs on GB10 (sm_121)",
)
def test_epilogue_statistics_do_not_see_padding_rows():
    """Zero row scales give the statistics of zero padding rows, bit for bit, whatever the padding rows hold."""
    from sglang.kernels.ops.gemm.gb10_cute_fp8 import fp8_cute_mm_qkv_norm_rope

    # H3's QKV projection: 56 heads of 128, hidden 5376; the live prefix ends inside a 32-row Q group.
    heads, dim, k = 56, 128, 5376
    n = 3 * heads * dim
    rows, pad_from = 1024, 1024 - 123
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    weight = (torch.randn(n, k, device=device, generator=gen) * 0.05).to(torch.float8_e4m3fn).t()
    weight_scale = torch.rand(n, device=device, generator=gen) + 0.5
    norm_weights = torch.rand(2, dim, device=device, generator=gen) + 0.5
    angles = torch.rand(rows, 48, device=device, generator=gen) * 6.28
    cos, sin = angles.cos(), angles.sin()

    def statistics(values, scales):
        # (qkv, K sum / V abs-max partials, Q chunk abs-max, K chunk extremes)
        return fp8_cute_mm_qkv_norm_rope(
            values, weight, scales, weight_scale, norm_weights=norm_weights, cos=cos, sin=sin,
            heads=heads, eps=1e-6, k_minmax=True,
        )

    live = (torch.randn(rows, k, device=device, generator=gen) * 2).to(torch.float8_e4m3fn)
    scales = torch.rand(rows, device=device, generator=gen) + 0.1
    zero_rows = live.clone()
    zero_rows[pad_from:] = 0
    reference = statistics(zero_rows, scales)

    for fill in (3.0, -40.0):
        padded = live.clone()
        padded[pad_from:] = torch.full((rows - pad_from, k), fill, device=device).to(torch.float8_e4m3fn)
        zero_scale = scales.clone()
        zero_scale[pad_from:] = 0
        actual = statistics(padded, zero_scale)
        for got, want in zip(actual, reference):
            assert torch.equal(got, want)
