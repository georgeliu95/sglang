# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the built-in GB10 BF16 head-group RDMA overlap pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
    gb10_head_pipeline as ghp,
    prepared_sage_attention as psa,
)


@dataclass
class _FakeV2GStats:
    """Matches FlashInfer V2GStats: four tensor fields plus four required metadata fields."""

    k_mean_global: torch.Tensor
    v_scale_global: torch.Tensor
    q_amax_final: torch.Tensor
    k_amax_final: torch.Tensor
    stats_protocol: str
    rank: int
    world_size: int
    used_sequence: int


def test_band_stats_preserves_metadata_fields_and_head_interleaving():
    world, local_heads = 8, 7
    heads = world * local_heads
    vals = torch.arange(heads, dtype=torch.float32).view(1, heads, 1)
    stats = _FakeV2GStats(
        k_mean_global=vals.clone(),
        v_scale_global=vals.clone(),
        q_amax_final=vals.clone(),
        k_amax_final=vals.clone(),
        stats_protocol="v2g",
        rank=3,
        world_size=world,
        used_sequence=37820,
    )
    bands = ghp.band_stats(stats, local_heads=local_heads, world=world)
    assert len(bands) == local_heads
    for g, band in enumerate(bands):
        assert band.stats_protocol == "v2g"
        assert band.rank == 3
        assert band.world_size == world
        assert band.used_sequence == 37820
        expected = [r * local_heads + g for r in range(world)]
        assert band.k_mean_global[0, :, 0].tolist() == expected


def test_deps_mode_falls_back_to_events_under_low_hw_connections(monkeypatch):
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    assert ghp._deps_mode() == "flags"
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "5")
    assert ghp._deps_mode() == "events"
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "6")
    assert ghp._deps_mode() == "flags"
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    assert ghp._deps_mode() == "flags"


def test_band_order_and_slot_specs_geometry():
    order = ghp.band_order(local_heads=7, world=8)
    assert len(order) == 56
    assert sorted(order) == list(range(56))
    # Band 0 holds each rank's head 0: [0, 7, 14, 21, 28, 35, 42, 49]
    assert order[:8] == [0, 7, 14, 21, 28, 35, 42, 49]

    specs = ghp.slot_specs(8, (4736, 56, 128))
    assert len(specs) == 15  # 7 input + 7 output + 1 stats
    assert all(op == "all_to_all" for _, op in specs[:14])
    assert specs[14] == (56 * (6 * 128 + 2) * 4, "all_gather")
    assert all(n % 128 == 0 for n, _ in specs[:7])
    assert all(n == 4736 * 128 * 2 for n, _ in specs[7:14])


def test_slot_specs_rejects_invalid_geometry():
    with pytest.raises(ValueError):
        ghp.slot_specs(3, (64, 12, 128))
    with pytest.raises(ValueError):
        ghp.slot_specs(8, (64, 56, 64))
    with pytest.raises(ValueError):
        ghp.slot_specs(8, (64, 50, 128))


def test_try_head_pipeline_forward_rejects_cpu_or_disabled_nccl_free(monkeypatch):
    q = torch.empty((64, 56, 128), dtype=torch.bfloat16)
    impl = SimpleNamespace(
        softmax_scale=0.1,
        layer_enabled=True,
        schedule=SimpleNamespace(n_q=4, n_k=4, sparsity=0.75, min_seq_len=4096),
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.distributed.spark_collectives.nccl_free",
        lambda: True,
    )
    assert (
        psa._try_head_pipeline_forward(
            q,
            q,
            q,
            group=None,
            used=512,
            world=8,
            impl=impl,
            query_block_mask=None,
            run_dense=True,
            transport=None,
        )
        is None
    )


@pytest.mark.parametrize("run_dense", [True, False])
def test_try_head_pipeline_forward_dispatches_bf16_lossless(monkeypatch, run_dense):
    captured = {}

    class _FakeCudaTensor:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 3
        shape = (4736, 56, 128)

    fake = _FakeCudaTensor()
    mask = torch.ones((591,), dtype=torch.bool)
    sentinel = object()

    def _fake_forward(q, k, v, **kwargs):
        captured["kwargs"] = kwargs
        return sentinel

    impl = SimpleNamespace(
        softmax_scale=128**-0.5,
        layer_enabled=True,
        schedule=SimpleNamespace(n_q=4, n_k=4, sparsity=0.75, min_seq_len=4096),
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.distributed.spark_collectives.nccl_free",
        lambda: True,
    )
    monkeypatch.setattr(psa, "_load_head_pipeline_forward", lambda: _fake_forward)
    monkeypatch.setattr(psa, "_group_supports_head_pipeline", lambda group: True)

    res = psa._try_head_pipeline_forward(
        fake,
        fake,
        fake,
        group="fake-group",
        used=37820,
        world=8,
        impl=impl,
        query_block_mask=mask,
        run_dense=run_dense,
        transport=None,
    )
    assert res is sentinel
    assert captured["kwargs"]["routed"] is (not run_dense)
    assert captured["kwargs"]["mask"] is (None if run_dense else mask)
    assert captured["kwargs"]["used"] == 37820
    assert captured["kwargs"]["schedule"] is impl.schedule
