"""Host-pool sizing of the Spark RDMA delivery and the text encoder's place in the checkpoint-cache drop."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.distributed import spark_collectives as sc

MiB = 1 << 20


@pytest.fixture
def sized(monkeypatch):
    """host_bytes(world, count, dtype) -> count: each planned communicator shows up as its element count."""
    calls: list[tuple[int, int]] = []

    def host_bytes(world, count, dtype, **_):
        calls.append((world, count))
        return count

    package = types.ModuleType("ulysses_head_pipeline")
    spark_rdma = types.ModuleType("ulysses_head_pipeline.spark_rdma")
    spark_rdma.host_bytes = host_bytes
    package.spark_rdma = spark_rdma
    monkeypatch.setitem(sys.modules, "ulysses_head_pipeline", package)
    monkeypatch.setitem(sys.modules, "ulysses_head_pipeline.spark_rdma", spark_rdma)
    monkeypatch.setattr(sc, "_gatherers", {})
    return calls


def _group(ranks=tuple(range(8))):
    return SimpleNamespace(world_size=len(ranks), ranks=list(ranks))


def test_new_rank_set_counts_its_slice_communicator_then_exact_sizes(sized) -> None:
    logits = 2 * MiB + 4096
    need = sc.pinned_need([(_group(), [logits]), (_group(), [None])])
    # one rank set: slice communicator, the logits size, then the unknown VAE size at its bound
    assert sized == [(8, 8 * sc._SLICE_BYTES), (8, 8 * logits), (8, 8 * sc._EXACT_MAX_BYTES)]
    assert need == 8 * sc._SLICE_BYTES + 8 * logits + 8 * sc._EXACT_MAX_BYTES


def test_open_communicators_and_sizes_without_one_add_nothing(sized) -> None:
    sc._gatherers[tuple(range(8))] = SimpleNamespace(exact={3 * MiB: object()})
    sizes = [
        3 * MiB,  # already open
        sc._SLICE_BYTES * 2,  # a whole number of slices: the slice communicator carries it
        sc._EXACT_MAX_BYTES + 1,  # too large for an exact communicator
        5 * MiB,  # takes the last free exact size
        7 * MiB,  # none left
    ]
    assert sc.pinned_need([(_group(), sizes)]) == 8 * 5 * MiB
    assert sized == [(8, 8 * 5 * MiB)]


def test_single_rank_groups_need_nothing(sized) -> None:
    assert sc.pinned_need([(_group((0,)), [None])]) == 0
    assert sized == []


def test_text_encoder_registers_its_checkpoint_directory(monkeypatch, tmp_path) -> None:
    from sglang.multimodal_gen.runtime.loader.component_loaders import (
        text_encoder_loader,
    )

    class Stop(Exception):
        pass

    def stop(**_):
        raise Stop

    monkeypatch.setattr(text_encoder_loader, "get_diffusers_component_config", stop)
    loader = text_encoder_loader.TextEncoderLoader()
    monkeypatch.setattr(
        loader, "resolve_component_weights_path", lambda path, *_: path
    )
    server_args = SimpleNamespace(model_paths={})
    with pytest.raises(Stop):
        loader.load_customized(str(tmp_path), server_args, "text_encoder")
    assert server_args.model_paths == {"text_encoder": str(tmp_path)}


def test_logits_columns_of_the_final_layer() -> None:
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        MiniMaxH3FinalLayer,
    )

    layer = MiniMaxH3FinalLayer.__new__(MiniMaxH3FinalLayer)
    torch.nn.Module.__init__(layer)
    layer.video_out = SimpleNamespace(output_size_per_partition=64)
    layer.audio_out = SimpleNamespace(output_size_per_partition=64)
    layer._pdd_heads = None
    assert layer.logits_columns() == 128
    layer._pdd_heads = {
        "video_out.weight": torch.empty(3, 48, 8),
        "audio_out.weight": torch.empty(3, 16, 8),
    }
    assert layer.logits_columns() == 64


def test_startup_reservation_covers_a_request_at_the_declared_maximum(monkeypatch, sized) -> None:
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3DiTArchConfig,
    )
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3

    calls = {}
    runtime = types.ModuleType("ulysses_head_pipeline.hq_sage.runtime")

    def pinned_bytes(world, shape, *, output):
        calls["attention"] = (world, shape, output)
        return 1000

    runtime.pinned_bytes = pinned_bytes
    hq_sage = types.ModuleType("ulysses_head_pipeline.hq_sage")
    hq_sage.runtime = runtime
    monkeypatch.setitem(sys.modules, "ulysses_head_pipeline.hq_sage", hq_sage)
    monkeypatch.setitem(sys.modules, "ulysses_head_pipeline.hq_sage.runtime", runtime)
    monkeypatch.setattr(minimax_h3, "_SPARK_RDMA_ATTENTION", True)
    monkeypatch.setattr(minimax_h3, "get_ulysses_ctx", lambda: (8, 0))
    monkeypatch.setattr(minimax_h3, "get_ring_ctx", lambda: (1, 0))
    monkeypatch.setattr(minimax_h3, "get_tp_world_size", lambda: 1)
    arch = MiniMaxH3DiTArchConfig()
    server_args = SimpleNamespace(
        minimax_h3_ulysses_max_seq_len=37888,
        pipeline_config=SimpleNamespace(dit_config=SimpleNamespace(arch_config=arch)),
    )

    reserved = minimax_h3.spark_host_pool_reservation(server_args, _group(), _group())

    rows = 37888 // 8
    assert calls["attention"] == (8, (rows, arch.num_attention_heads, arch.attention_head_dim), "e4m3h")
    logits = rows * (arch.latents_dim * 4 + arch.audio_latents_dim) * 4
    gathers = 8 * sc._SLICE_BYTES + 8 * logits + 8 * sc._EXACT_MAX_BYTES  # (sized: host_bytes -> element count)
    assert reserved == int((1000 + gathers) * (1 + minimax_h3._SPARK_HOST_POOL_MARGIN))
