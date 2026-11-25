# SPDX-License-Identifier: Apache-2.0
"""Direct-I/O AdaLN build and prefetch (minimax_h3_adaln_io)."""

import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.models.dits import (
    minimax_h3_adaln_cache as adaln_cache,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
    MiniMaxH3AdalnCache,
    _gemm_jobs,
    _plan_key,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_io import (
    StagedDirectReader,
    read_safetensors_header,
)
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)

_ARCH = MiniMaxH3DiTArchConfig(num_layers=3, hidden_size=4, time_embed_dim=3)
_BLOCK_WIDTH = 6 * MINIMAX_H3_ADALN_MODALITY_NUM * _ARCH.hidden_size
_FINAL_WIDTH = 2 * _ARCH.hidden_size

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _runtime() -> None:
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)


def _write_weights(path: Path, seed: int = 0) -> None:
    generator = torch.Generator().manual_seed(seed)

    def fill(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator)

    tensors = {}
    for layer in range(_ARCH.num_layers):
        prefix = f"blocks.{layer}.adaln_proj.linear"
        tensors[f"{prefix}.weight"] = fill(_BLOCK_WIDTH, _ARCH.time_embed_dim)
        tensors[f"{prefix}.bias"] = fill(_BLOCK_WIDTH)
    tensors["final_layer.adaln_proj.linear.weight"] = fill(
        _FINAL_WIDTH, _ARCH.time_embed_dim
    )
    tensors["final_layer.adaln_proj.linear.bias"] = fill(_FINAL_WIDTH)
    save_file(tensors, path)


def _embed(timesteps: torch.Tensor) -> torch.Tensor:
    return torch.stack([timesteps, timesteps * 2, timesteps * 3], dim=1)


def _schedule(steps: int = 12) -> list[torch.Tensor]:
    # Step 0: video and audio coincide (one timestep); then two per step.
    plans = [torch.tensor([0.0])]
    for step in range(1, steps):
        plans.append(torch.tensor([step / 100.0, step / 40.0]))
    return plans


def _online(tmp_path: Path, *, max_plans: int = 16, variant: str | None = None):
    _runtime()
    weights = tmp_path / "model.safetensors"
    if not weights.exists():
        _write_weights(weights)
    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(weights)],
        model_variant=variant,
        max_plans=max_plans,
        max_plan_width=2,
    )
    cache.load(torch.device("cuda"))
    return cache


def _slabs(cache, plans):
    slots = cache.resolve_slots(plans)
    lengths = [p.numel() for p in plans]
    blocks = [cache.block_params[int(s), :n] for s, n in zip(slots.tolist(), lengths)]
    finals = [cache.final_params[int(s), :n] for s, n in zip(slots.tolist(), lengths)]
    return blocks, finals


def _same(a, b) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a[0], b[0])) and all(
        torch.equal(x, y) for x, y in zip(a[1], b[1])
    )


def test_gemm_jobs_never_batch_sixteen_pairs():
    slots = [(0, 1, None)] + [(i, 2, None) for i in range(1, 21)]
    jobs = _gemm_jobs(slots, batched=True)
    assert [len(job) for job in jobs] == [1, 8, 8, 4]
    assert sorted(entry[0] for job in jobs for entry in job) == list(range(21))
    assert all(
        sum(entry[1] for entry in job) in (1, 2, 4, 8, 16, 64, 96) for job in jobs
    )
    assert [len(job) for job in _gemm_jobs(slots, batched=False)] == [1] * 21


@cuda
def test_staged_reader_copies_unaligned_ranges(tmp_path):
    data = torch.randint(
        0,
        256,
        (9 << 20,),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(1),
    )
    path = tmp_path / "blob.bin"
    path.write_bytes(data.numpy().tobytes())
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_io import (
        TensorExtent,
    )

    reader = StagedDirectReader(chunk_bytes=64 << 10, device=torch.device("cuda"))
    try:
        for offset, nbytes in (
            (0, 4096),
            (123, 1 << 20),
            (4095, 3 << 20),
            (len(data) - 777, 777),
        ):
            out = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            digest = hashlib.sha256()
            extent = TensorExtent(str(path), torch.uint8, (nbytes,), offset, nbytes)
            reader.read_into(extent, out, digest=digest)
            torch.cuda.current_stream().wait_event(reader.record())
            expected = data[offset : offset + nbytes]
            assert torch.equal(out.cpu(), expected)
            assert digest.hexdigest() == hashlib.sha256(expected.numpy()).hexdigest()
        assert reader.stats.bytes > 0
    finally:
        reader.release()


@cuda
def test_direct_batched_build_matches_reference(tmp_path, monkeypatch):
    plans = _schedule()
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_STAGING_MIB", "1")
    direct = _online(tmp_path)
    assert direct._reader is not None
    direct.build(plans, embed=_embed)
    assert direct._batched_ok is not None
    assert _same(_slabs(direct, plans), _slabs(reference, plans))


@cuda
def test_prefetch_matches_serial_build(tmp_path, monkeypatch):
    plans = _schedule()
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    cache = _online(tmp_path)
    assert cache.start_build(plans, embed=_embed)
    assert not cache.start_build(plans, embed=_embed)  # one at a time
    cache.build(plans, embed=_embed)  # joins the prefetch; everything hits
    assert cache._pending is None
    assert cache.stats.built_plans == len({_plan_key(p) for p in plans})
    assert _same(_slabs(cache, plans), _slabs(reference, plans))


@cuda
def test_weight_swap_rebuilds_from_the_new_checkpoint(tmp_path, monkeypatch):
    plans = _schedule()
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    cache = _online(tmp_path)
    cache.build(plans, embed=_embed)
    swapped = tmp_path / "swapped"
    swapped.mkdir()
    _write_weights(swapped / "model.safetensors", seed=1)
    reference = _online(swapped)
    reference.build(plans, embed=_embed)
    # what refresh_weight_derived_caches does after update_weights_from_disk
    cache.weight_files = [str(swapped / "model.safetensors")]
    cache.invalidate()
    cache.build(plans, embed=_embed)
    assert _same(_slabs(cache, plans), _slabs(reference, plans))


@cuda
def test_h3_shape_batched_gemm_is_bit_identical_to_per_plan():
    """The assumption behind the direct build's batched GEMM, at H3's shape."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randn(
        18 * 5376, 2688, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    bias = torch.randn(
        18 * 5376, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    inputs = torch.randn(
        96, 2688, device="cuda", dtype=torch.bfloat16, generator=generator
    )
    batched = torch.nn.functional.linear(inputs, weight, bias)
    for row in range(0, 96, 2):
        single = torch.nn.functional.linear(inputs[row : row + 2], weight, bias)
        assert torch.equal(batched[row : row + 2], single), f"plan at row {row} differs"


def test_online_option_resolves(monkeypatch):
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3AdalnOnline as Online,
        minimax_h3_adaln_options,
    )

    monkeypatch.delenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", raising=False)
    assert minimax_h3_adaln_options() == (o := minimax_h3_adaln_options())
    assert (o.online, o.direct) == (Online.CHECKPOINT, False)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "Direct")
    assert minimax_h3_adaln_options() == type(o)(Online.DIRECT)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "o_direct")
    with pytest.raises(ValueError, match="expected one of checkpoint, direct$"):
        minimax_h3_adaln_options()
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        minimax_h3_adaln_gpu_plans,
        minimax_h3_adaln_schedule_steps,
    )

    with pytest.raises(ValueError, match="ADALN_SCHEDULE_STEPS='50,x'"):
        minimax_h3_adaln_schedule_steps("50,x")
    monkeypatch.delenv(
        "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SCHEDULE_STEPS", raising=False
    )
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS", "64MiB")
    with pytest.raises(ValueError, match="ADALN_GPU_PLANS: "):
        minimax_h3_adaln_gpu_plans()


def test_direct_build_is_limited_to_tensor_parallelism_one(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    monkeypatch.setattr(adaln_cache, "get_tp_world_size", lambda: 2)
    online = MiniMaxH3AdalnCache(
        _ARCH, weight_files=[str(tmp_path / "w.safetensors")], max_plans=4
    )
    with pytest.raises(ValueError, match=r"tensor parallelism 1 only \(tp is 2\)"):
        online.load(torch.device("cpu"))


def test_malformed_sidecar_header_is_a_value_error(tmp_path):
    for header in (
        [],
        {"t": {"shape": [1], "data_offsets": [0, 2]}},
        {"t": {"dtype": "BF16", "shape": [float("inf")], "data_offsets": [0, 2]}},
    ):
        raw = json.dumps(header).encode()
        path = tmp_path / "bad.safetensors"
        path.write_bytes(struct.pack("<Q", len(raw)) + raw)
        with pytest.raises(ValueError, match="malformed safetensors header"):
            read_safetensors_header(str(path))
    path.write_bytes(struct.pack("<Q", 2**64 - 1))
    with pytest.raises(ValueError, match="header length .* exceeds the file"):
        read_safetensors_header(str(path))


@cuda
def test_prefetch_thread_that_cannot_start_returns_its_slots(tmp_path, monkeypatch):
    plans = _schedule()
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    cache = _online(tmp_path)

    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(adaln_cache.threading.Thread, "start", refuse)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        cache.start_build(plans, embed=_embed)
    assert cache._pending is None and len(cache._free_slots) == cache.max_plans


@cuda
def test_prefetch_that_fails_after_reserving_returns_its_slots(tmp_path, monkeypatch):
    plans = _schedule()
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    cache = _online(tmp_path)

    def no_event(*args, **kwargs):
        raise RuntimeError("CUDA error: out of memory")

    with monkeypatch.context() as patched:
        patched.setattr(torch.cuda, "Event", no_event)
        with pytest.raises(RuntimeError, match="out of memory"):
            cache.start_build(plans, embed=_embed)
    assert cache._pending is None and len(cache._free_slots) == cache.max_plans
