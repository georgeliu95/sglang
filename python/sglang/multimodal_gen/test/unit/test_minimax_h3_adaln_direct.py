# SPDX-License-Identifier: Apache-2.0
"""Direct-I/O AdaLN build, prefetch and sidecar export/load (minimax_h3_adaln_io)."""

import hashlib
import json
import struct
from pathlib import Path

import pytest
import torch
from safetensors.torch import safe_open, save_file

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
    DIRECT_ALIGN,
    StagedDirectReader,
    read_safetensors_header,
    write_aligned_safetensors,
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
    return cache.load(torch.device("cuda"))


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


def test_aligned_safetensors_round_trip(tmp_path):
    path = tmp_path / "t.safetensors"
    tensors = [
        ("big", torch.arange(3000, dtype=torch.float32).reshape(30, 100).bfloat16()),
        ("times", torch.tensor([[0.5, 0.25]])),
        ("lengths", torch.tensor([2], dtype=torch.int64)),
    ]
    digests = write_aligned_safetensors(str(path), tensors, {"format_version": "2"})
    with open(path, "rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
    assert (8 + header_len) % DIRECT_ALIGN == 0
    extents, metadata = read_safetensors_header(str(path))
    assert extents["big"].offset % DIRECT_ALIGN == 0
    with safe_open(str(path), framework="pt") as handle:
        for name, tensor in tensors:
            assert torch.equal(handle.get_tensor(name), tensor)
            raw = tensor.reshape(-1).view(torch.uint8).numpy()
            assert metadata[f"sha256.{name}"] == hashlib.sha256(raw).hexdigest()
            assert digests[name] == metadata[f"sha256.{name}"]
    with pytest.raises(FileExistsError):
        write_aligned_safetensors(str(path), tensors, {})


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
def test_export_then_direct_sidecar_load(tmp_path, monkeypatch):
    plans = _schedule()
    sidecar = tmp_path / "adaln-sidecar.safetensors"
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT", str(sidecar))
    online = _online(tmp_path, variant="fl2va")
    # An export run's request ends right after writing, through the request's error path.
    with pytest.raises(
        adaln_cache.MiniMaxH3AdalnExportFinished, match="sidecar written to"
    ):
        online.build(plans, embed=_embed)
    assert sidecar.exists()
    extents, metadata = read_safetensors_header(str(sidecar))
    assert metadata["model_variant"] == "fl2va"
    assert extents["block_params"].offset % DIRECT_ALIGN == 0

    loaded = MiniMaxH3AdalnCache(_ARCH, path=str(sidecar), model_variant="fl2va")
    loaded.load(torch.device("cuda"))
    assert loaded.block_params.is_cuda
    assert _same(_slabs(loaded, plans), _slabs(online, plans))

    # A flipped byte inside block_params must be caught, not loaded.
    corrupt = tmp_path / "corrupt.safetensors"
    raw = bytearray(sidecar.read_bytes())
    raw[extents["block_params"].offset + 10] ^= 0xFF
    corrupt.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256"):
        MiniMaxH3AdalnCache(_ARCH, path=str(corrupt), model_variant="fl2va").load(
            torch.device("cuda")
        )

    # Where O_DIRECT is refused, the sidecar is read through safetensors, checked the same way.
    def refused(*args, **kwargs):
        raise OSError("O_DIRECT not supported here")

    monkeypatch.setattr(MiniMaxH3AdalnCache, "_read_sidecar_direct", refused)
    with pytest.raises(ValueError, match="sha256"):
        MiniMaxH3AdalnCache(_ARCH, path=str(corrupt), model_variant="fl2va").load(
            torch.device("cuda")
        )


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


# -- entry layout ----------------------------------------------------------------------------------


def _t2va_combos(plans):
    """slot x 3 + type: visual/text on the smaller (video) timestep, audio on the other."""
    combos = []
    for plan in plans:
        audio_slot = plan.numel() - 1
        combos.append(frozenset({0, 1, audio_slot * 3 + 2}))
    return combos


def _entry_online(tmp_path: Path, *, max_plans: int = 16, variant: str | None = None):
    _runtime()
    weights = tmp_path / "model.safetensors"
    if not weights.exists():
        _write_weights(weights)
    cache = adaln_cache.MiniMaxH3AdalnEntryCache(
        _ARCH,
        weight_files=[str(weights)],
        model_variant=variant,
        max_plans=max_plans,
        max_plan_width=2,
    )
    return cache.load(torch.device("cuda"))


def _blocks(cache, plans):
    slots = cache.resolve_slots(plans).tolist()
    return [
        cache.block_all(
            cache_plan_index=torch.tensor(slot, device="cuda"), num_timesteps=p.numel()
        )
        for slot, p in zip(slots, plans)
    ]


def _same_on(entry_blocks, reference_blocks, combos) -> bool:
    for step_entry, step_ref, used in zip(entry_blocks, reference_blocks, combos):
        for layer_entry, layer_ref in zip(step_entry, step_ref):
            for vec_entry, vec_ref in zip(layer_entry, layer_ref):
                for row in range(vec_ref.shape[0]):
                    if row in used:
                        if not torch.equal(vec_entry[row], vec_ref[row]):
                            return False
                    elif vec_entry[row].abs().max().item() != 0:
                        return False  # unused pairs read the zero row
    return True


@cuda
def test_entry_build_keeps_only_used_pairs(tmp_path, monkeypatch):
    plans = _schedule()
    combos = _t2va_combos(plans)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    entry = _entry_online(tmp_path)
    assert (
        entry.entry_params.shape[0] == 16 * (2 + 1) + 1
    )  # plans x (width + 1) + zero row
    entry.build(plans, embed=_embed, step_combos=combos)
    assert len(entry._free_entries) == 16 * 3 - 3 * len(plans)
    assert _same_on(_blocks(entry, plans), _blocks(reference, plans), combos)
    entry.build(plans, embed=_embed, step_combos=combos)  # pure hit
    assert entry.stats.built_plans == len(plans)


@cuda
def test_entry_prefetch_then_extra_pair(tmp_path, monkeypatch):
    plans = _schedule()
    combos = _t2va_combos(plans)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    entry = _entry_online(tmp_path)
    assert entry.start_build(plans, embed=_embed, step_combos=combos)
    # Denoising finds one more pair on the last step (audio timestep, visual):
    # the prefetched entries land, the extra one is built into the same plan.
    wider = list(combos)
    wider[-1] = combos[-1] | {3}
    entry.build(plans, embed=_embed, step_combos=wider)
    assert entry._pending is None
    assert _same_on(_blocks(entry, plans), _blocks(reference, plans), wider)


@cuda
def test_entry_export_and_selective_sidecar_load(tmp_path, monkeypatch):
    plans = _schedule()
    combos = _t2va_combos(plans)
    sidecar = tmp_path / "adaln-entries.safetensors"
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT", str(sidecar))
    exporter = _entry_online(tmp_path, variant="fl2va")
    # The exporting request had no audio rows on plan 1, so it records 2 pairs there.
    export_combos = list(combos)
    export_combos[1] = frozenset({0, 1})
    with pytest.raises(adaln_cache.MiniMaxH3AdalnExportFinished):
        exporter.build(plans, embed=_embed, step_combos=export_combos)
    monkeypatch.delenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT")

    extents, metadata = read_safetensors_header(str(sidecar))
    assert metadata["format_version"] == "3"
    entries = extents["entry_params"]
    assert entries.shape[:3] == (3, len(plans), 2)
    assert (
        entries.offset % DIRECT_ALIGN == 0
        and (entries.shape[3] * 2) % DIRECT_ALIGN == 0
    )
    assert json.loads(metadata["used_combos"]) == [sorted(c) for c in export_combos]
    assert adaln_cache.adaln_sidecar_format(str(sidecar)) == "3"

    loaded = adaln_cache.MiniMaxH3AdalnEntryCache(
        _ARCH, path=str(sidecar), model_variant="fl2va"
    )
    loaded.load(torch.device("cuda"))
    assert sum(len(rows) for rows in loaded._entry_rows.values()) == 3 * len(plans) - 1
    assert _same_on(_blocks(loaded, plans), _blocks(reference, plans), export_combos)
    # A later request that does carry audio rows on plan 1 reads that entry on demand.
    loaded.ensure_entries(plans, step_combos=combos)
    assert _same_on(_blocks(loaded, plans), _blocks(reference, plans), combos)
    # Past plans x (width + 1) pairs the table refuses rather than overrun.
    wider = list(combos)
    wider[2] = combos[2] | {3}
    with pytest.raises(ValueError, match="entry table is full"):
        loaded.ensure_entries(plans, step_combos=wider)

    # A flipped byte in a used entry is caught by its per-entry sha256.
    raw = bytearray(sidecar.read_bytes())
    raw[entries.offset + 100] ^= 0xFF  # type 0, plan 0, timestep 0 is always used
    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256"):
        adaln_cache.MiniMaxH3AdalnEntryCache(
            _ARCH, path=str(corrupt), model_variant="fl2va"
        ).load(torch.device("cuda"))


def test_adaln_step_combos_use_every_row():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MiniMaxH3DenoiseBranch,
    )

    branch = MiniMaxH3DenoiseBranch.__new__(MiniMaxH3DenoiseBranch)
    # visual, text, padding (-1 -> visual), audio
    branch.adaln_token_tags = torch.tensor([0, 0, 1, 1, -1, 2]).clamp(min=0)
    two = torch.tensor([0, 0, 0, 0, 0, 1])  # audio rows on the second timestep
    one = torch.zeros(6, dtype=torch.long)
    plan = [(None, one, None), (None, two, None), (None, two, None)]
    combos = branch.adaln_step_combos(plan)
    assert combos == [frozenset({0, 1, 2}), frozenset({0, 1, 5}), frozenset({0, 1, 5})]


def _warnings(monkeypatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(
        adaln_cache.logger, "warning", lambda msg, *args: seen.append(msg % args)
    )
    return seen


def test_preflight_takes_the_same_decisions_from_every_rank_s_facts():
    def decide(everyone, configured=True):
        return adaln_cache._adaln_preflight(everyone, sidecar_configured=configured)

    # The sidecar: on every rank or on none, with each failing rank named.
    good = {"sidecar": ""}
    bad = {"sidecar": "MiniMax H3 AdaLN cache fails its sha256"}
    assert decide([good, good]).use_sidecar
    plan = decide([good, bad, good])
    assert not plan.use_sidecar and plan.sidecar_problems == [
        "rank 1: MiniMax H3 AdaLN cache fails its sha256"
    ]
    assert "not used" in plan.describe("/s.safetensors")
    plan = decide([{"sidecar": None}] * 2, configured=False)
    assert not plan.use_sidecar and plan.describe(None) == "online build per rank"
    with pytest.raises(ValueError, match="different settings .AdaLN host tier bytes"):
        decide(
            [
                {"sidecar": None, "settings": {"AdaLN host tier bytes": b}}
                for b in (0, 8)
            ],
            configured=False,
        )


# -- the online build as the sidecar's fallback (startup only) -------------------------------------


def _export_sidecar(
    tmp_path, monkeypatch, plans, *, entries: bool = False, combos=None
) -> Path:
    sidecar = tmp_path / (
        "adaln-entries.safetensors" if entries else "adaln-plans.safetensors"
    )
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT", str(sidecar))
    exporter = (_entry_online if entries else _online)(tmp_path, variant="fl2va")
    with pytest.raises(adaln_cache.MiniMaxH3AdalnExportFinished):
        exporter.build(plans, embed=_embed, step_combos=combos)
    monkeypatch.delenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT")
    return sidecar


def _sidecar_first(tmp_path, sidecar, *, entries: bool = False, variant: str = "fl2va"):
    """A cache built the way the loader does with a sidecar path: the checkpoint as its fallback."""
    cls = adaln_cache.MiniMaxH3AdalnEntryCache if entries else MiniMaxH3AdalnCache
    cache = cls(
        _ARCH,
        path=str(sidecar),
        weight_files=[str(tmp_path / "model.safetensors")],
        model_variant=variant,
        max_plans=16,
        max_plan_width=2,
    )
    return cache.load(torch.device("cuda"))


def _corrupt(sidecar: Path, tensor: str, at: int = 10) -> Path:
    extents, _ = read_safetensors_header(str(sidecar))
    raw = bytearray(sidecar.read_bytes())
    raw[extents[tensor].offset + at] ^= 0xFF
    out = sidecar.with_name("corrupt-" + sidecar.name)
    out.write_bytes(bytes(raw))
    return out


@cuda
def test_usable_sidecar_drops_its_online_fallback(tmp_path, monkeypatch):
    plans = _schedule()
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans)
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    cache = _sidecar_first(tmp_path, sidecar)
    assert (
        cache.path == str(sidecar) and cache.weight_files is None
    )  # sidecar-only from here on
    assert _same(_slabs(cache, plans), _slabs(reference, plans))
    assert not cache.start_build(
        plans, embed=_embed
    )  # no online prefetch behind a sidecar
    with pytest.raises(ValueError, match="SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT"):
        cache.resolve_slots(_schedule(16)[12:])  # a plan it was not exported with


@cuda
@pytest.mark.parametrize("problem", ["missing", "variant", "sha256"])
def test_unusable_sidecar_falls_back_to_the_online_build(
    tmp_path, monkeypatch, problem
):
    plans = _schedule()
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans)
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    variant = "fl2va"
    if problem == "missing":
        sidecar = tmp_path / "absent.safetensors"
    elif problem == "variant":
        variant = "ref2va"
    else:
        sidecar = _corrupt(sidecar, "block_params")
    warned = _warnings(monkeypatch)
    cache = _sidecar_first(tmp_path, sidecar, variant=variant)
    assert len(warned) == 1 and "building the AdaLN table online" in warned[0]
    assert "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT" in warned[0]
    assert cache.path is None and cache.weight_files is not None
    cache.build(plans, embed=_embed)
    assert _same(_slabs(cache, plans), _slabs(reference, plans))
    # Without a checkpoint to build from, the same sidecar is an error that says how to export one.
    with pytest.raises(
        ValueError, match="cannot be used .*SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT"
    ):
        MiniMaxH3AdalnCache(_ARCH, path=str(sidecar), model_variant=variant).load(
            torch.device("cuda")
        )


@cuda
def test_corrupt_entry_sidecar_falls_back_to_the_online_entry_build(
    tmp_path, monkeypatch
):
    plans = _schedule()
    combos = _t2va_combos(plans)
    # The rejected format-3 sidecar falls back to the entry layout only where ONLINE selects it.
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct-entry")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans, entries=True, combos=combos)
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    warned = _warnings(monkeypatch)
    cache = _sidecar_first(
        tmp_path, _corrupt(sidecar, "entry_params", at=100), entries=True
    )
    assert len(warned) == 1 and "sha256" in warned[0]
    # the failed load left nothing behind: the online table has its own size and free lists
    assert cache._sidecar_entries is None and cache.max_plans == 16
    assert len(cache._free_slots) == 16 and not cache._slots
    cache.build(plans, embed=_embed, step_combos=combos)
    assert _same_on(_blocks(cache, plans), _blocks(reference, plans), combos)


def test_online_option_resolves(monkeypatch):
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3AdalnOnline as Online,
        minimax_h3_adaln_options,
    )

    monkeypatch.delenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", raising=False)
    assert minimax_h3_adaln_options() == (o := minimax_h3_adaln_options())
    assert (o.online, o.direct, o.entry) == (Online.CHECKPOINT, False, False)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "Direct")
    assert minimax_h3_adaln_options() == type(o)(Online.DIRECT)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "o_direct")
    with pytest.raises(
        ValueError, match="expected one of checkpoint, direct, direct-entry"
    ):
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


@cuda
def test_uncovered_request_reserves_no_sidecar_entries(tmp_path, monkeypatch):
    plans = _schedule()
    combos = _t2va_combos(plans)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    # The exporting request had no audio rows on plan 1: a later request reads that entry on demand.
    export_combos = list(combos)
    export_combos[1] = frozenset({0, 1})
    sidecar = _export_sidecar(
        tmp_path, monkeypatch, plans, entries=True, combos=export_combos
    )
    loaded = adaln_cache.MiniMaxH3AdalnEntryCache(
        _ARCH, path=str(sidecar), model_variant="fl2va"
    )
    loaded.load(torch.device("cuda"))
    free = len(loaded._free_entries)
    rows = {slot: dict(r) for slot, r in loaded._entry_rows.items()}
    # Plan 1 would need an on-demand entry, but the last plan is not in the sidecar at all.
    uncovered = _schedule(16)[12:13]
    for _ in range(3):
        with pytest.raises(ValueError, match="does not cover"):
            loaded.ensure_entries(
                plans + uncovered, step_combos=combos + [frozenset({0})]
            )
    assert len(loaded._free_entries) == free
    assert {slot: dict(r) for slot, r in loaded._entry_rows.items()} == rows
    loaded.ensure_entries(
        plans, step_combos=combos
    )  # the covered request still reads its entry
    assert len(loaded._free_entries) == free - 1


def _with_metadata(sidecar: Path, name: str, value) -> Path:
    """A copy of the sidecar whose header metadata[name] is replaced, or dropped for None (header length kept)."""
    raw = bytearray(sidecar.read_bytes())
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    if value is None:
        del header["__metadata__"][name]
    else:
        header["__metadata__"][name] = json.dumps(value)
    text = json.dumps(header, separators=(",", ":")).encode()
    assert len(text) <= n
    raw[8 : 8 + n] = text + b" " * (n - len(text))
    out = sidecar.with_name(f"{name}-" + sidecar.name)
    out.write_bytes(bytes(raw))
    return out


@cuda
@pytest.mark.parametrize(
    "name, value, message",
    [
        ("used_combos", [[0, 1]], "used_combos should hold one list per plan"),
        ("used_combos", "x", "used_combos should hold one list per plan"),
        ("entry_sha256", ["00"], "entry_sha256 should hold"),
        ("entry_sha256", None, "entry_sha256 is missing"),
    ],
)
def test_malformed_entry_metadata_falls_back(
    tmp_path, monkeypatch, name, value, message
):
    plans = _schedule()
    combos = _t2va_combos(plans)
    # The rejected format-3 sidecar falls back to the entry layout only where ONLINE selects it.
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct-entry")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans, entries=True, combos=combos)
    warned = _warnings(monkeypatch)
    cache = _sidecar_first(tmp_path, _with_metadata(sidecar, name, value), entries=True)
    assert len(warned) == 1 and message in warned[0]
    assert cache.path is None and cache._sidecar_entries is None
    with pytest.raises(ValueError, match=message):
        adaln_cache.MiniMaxH3AdalnEntryCache(
            _ARCH, path=str(_with_metadata(sidecar, name, value)), model_variant="fl2va"
        ).load(torch.device("cuda"))


def test_direct_build_tp_limit_applies_only_to_the_online_build(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    monkeypatch.setattr(adaln_cache, "_parallel_sizes", lambda: (2, 1, 2))
    weights = [str(tmp_path / "w.safetensors")]
    online = MiniMaxH3AdalnCache(_ARCH, weight_files=weights, max_plans=4)
    with pytest.raises(ValueError, match=r"tensor parallelism 1 only \(tp is 2\)"):
        online.load(torch.device("cpu"))
    # A sidecar that loads needs no online build, whatever ONLINE says.
    monkeypatch.setattr(MiniMaxH3AdalnCache, "_probe_sidecar", lambda self, d: "")
    served = MiniMaxH3AdalnCache(
        _ARCH, path=str(tmp_path / "s.safetensors"), weight_files=weights, max_plans=4
    )
    assert served.load(torch.device("cpu")) is served and served.weight_files is None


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
        with pytest.raises(ValueError):
            adaln_cache.adaln_sidecar_format(str(path))
    path.write_bytes(struct.pack("<Q", 2**64 - 1))
    with pytest.raises(ValueError, match="header length .* exceeds the file"):
        read_safetensors_header(str(path))
    assert adaln_cache._sidecar_digest(str(path)) == ""  # the probe reports it


def test_export_run_ranks_agree_on_the_build(tmp_path, monkeypatch):
    """One rank's failed build ends the export on every rank instead of leaving rank 0 in the export's gather."""
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT", str(tmp_path / "x"))
    cache = MiniMaxH3AdalnCache(
        _ARCH, weight_files=[str(tmp_path / "w.safetensors")], max_plans=4
    )
    gathered = []

    def gather(facts):
        gathered.append(facts)
        return [facts, {"problem": "OSError: read failed on the peer"}]

    monkeypatch.setattr(adaln_cache, "_gather_world", gather)
    monkeypatch.setattr(cache, "_build_plans", lambda *a, **k: {})
    with pytest.raises(RuntimeError, match="build failed on rank 1: OSError"):
        cache.build([torch.tensor([0.5])], embed=_embed)
    assert gathered == [{"problem": ""}] and not (tmp_path / "x").exists()

    def broken(*args, **kwargs):
        raise OSError("short read")

    monkeypatch.setattr(cache, "_build_plans", broken)
    with pytest.raises(RuntimeError, match="build failed on rank 0: OSError: short"):
        cache.build([torch.tensor([0.5])], embed=_embed)
    # A warmup request is not the export's: its failure is local.
    with pytest.raises(OSError):
        cache.build([torch.tensor([0.5])], embed=_embed, exportable=False)
    assert len(gathered) == 2


def test_entry_table_needs_cuda(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct-entry")
    weights = tmp_path / "model.safetensors"
    _write_weights(weights)
    online = adaln_cache.MiniMaxH3AdalnEntryCache(
        _ARCH, weight_files=[str(weights)], max_plans=4, max_plan_width=2
    )
    with pytest.raises(ValueError, match="direct-entry builds its table on a CUDA"):
        online.load(torch.device("cpu"))
    # A format-3 sidecar cannot load there either; ONLINE=checkpoint falls back to
    # the plan table on that device.
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "checkpoint")
    warned = _warnings(monkeypatch)
    cache = adaln_cache.MiniMaxH3AdalnEntryCache(
        _ARCH,
        path=str(tmp_path / "entries.safetensors"),
        weight_files=[str(weights)],
        max_plans=4,
        max_plan_width=2,
    ).load(torch.device("cpu"))
    assert type(cache) is MiniMaxH3AdalnCache and cache.path is None
    assert "onto a CUDA device" in warned[0]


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
def test_failed_entry_publication_returns_slots_and_entries(tmp_path, monkeypatch):
    plans = _schedule()
    combos = _t2va_combos(plans)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    cache = _entry_online(tmp_path)
    free = len(cache._free_entries)

    def no_memory(self, writes):
        raise torch.OutOfMemoryError("CUDA out of memory")

    with monkeypatch.context() as patched:
        patched.setattr(
            adaln_cache.MiniMaxH3AdalnEntryCache, "_prepare_publication", no_memory
        )
        with pytest.raises(torch.OutOfMemoryError):
            cache.build(plans, embed=_embed, step_combos=combos)
    assert not cache._slots and len(cache._free_slots) == cache.max_plans
    assert len(cache._free_entries) == free and not cache._entry_rows
    cache.build(plans, embed=_embed, step_combos=combos)
    assert _same_on(_blocks(cache, plans), _blocks(reference, plans), combos)


def test_sidecar_without_a_checkpoint_to_check_against_warns():
    cache = MiniMaxH3AdalnCache(_ARCH, path="/sidecar.safetensors")
    warned = []
    cache_logger = adaln_cache.logger
    original = cache_logger.warning
    cache_logger.warning = lambda msg, *args: warned.append(msg % args)
    try:
        cache._check_sidecar_source({"source_sha256": "0" * 32})
    finally:
        cache_logger.warning = original
    assert "no native-layout checkpoint to check it against" in warned[0]


@cuda
def test_sidecar_replaced_while_loading_is_not_used(tmp_path, monkeypatch):
    plans = _schedule()
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans)
    digests = iter(["before", "after"])
    monkeypatch.setattr(adaln_cache, "_sidecar_digest", lambda path: next(digests))
    warned = _warnings(monkeypatch)
    cache = _sidecar_first(tmp_path, sidecar)
    assert cache.path is None and "changed while it was loading" in warned[0]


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


def test_startup_refuses_ranks_configured_differently(monkeypatch):
    """A node without the sidecar path (or with EXPORT alone) is refused on every rank at DiT load."""
    config = {"--minimax-h3-adaln-cache-path": True, "--minimax-h3-adaln-online": False}
    other = dict(config, **{"--minimax-h3-adaln-cache-path": False})
    monkeypatch.setattr(
        adaln_cache, "_gather_world", lambda facts: [facts, {"config": other}]
    )
    with pytest.raises(
        ValueError,
        match=r"configured differently \(--minimax-h3-adaln-cache-path: rank 0 True, rank 1 False\)",
    ):
        adaln_cache.agree_adaln_configuration(config)
    monkeypatch.setattr(adaln_cache, "_gather_world", lambda facts: [facts, facts])
    adaln_cache.agree_adaln_configuration(config)  # the same everywhere: fine
    # A variable set on one node only is a difference for every rank alike.
    extra = dict(config, SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SHARE="auto")
    monkeypatch.setattr(
        adaln_cache, "_gather_world", lambda facts: [facts, {"config": extra}]
    )
    with pytest.raises(ValueError, match="ADALN_SHARE: rank 0 None, rank 1 'auto'"):
        adaln_cache.agree_adaln_configuration(config)
    with pytest.raises(ValueError, match="rank 1: SGLANG_DIFFUSION_MINIMAX_H3_ADALN"):
        adaln_cache._check_startup_agreement(
            [
                {"errors": []},
                {"errors": ["SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE='x'"]},
            ]
        )


def test_unreadable_setting_is_refused_after_the_gather(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "o_direct")
    gathered = []
    real = adaln_cache._gather_world
    monkeypatch.setattr(
        adaln_cache,
        "_gather_world",
        lambda facts: gathered.append(facts) or real(facts),
    )
    cache = MiniMaxH3AdalnCache(
        _ARCH, weight_files=[str(tmp_path / "w.safetensors")], max_plans=4
    )
    with pytest.raises(ValueError, match="could not be read .*expected one of"):
        cache.load(torch.device("cpu"))
    assert len(gathered) == 1  # the other ranks were told, not left waiting


def test_export_with_data_parallelism_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT", str(tmp_path / "x"))
    monkeypatch.setattr(adaln_cache, "_parallel_sizes", lambda: (8, 2, 1))
    cache = MiniMaxH3AdalnCache(
        _ARCH,
        weight_files=[str(tmp_path / "w.safetensors")],
        max_plans=4,
        max_plan_width=2,
    )
    with pytest.raises(ValueError, match="needs one data-parallel replica, not 2"):
        cache.load(torch.device("cpu"))


@cuda
def test_rejected_sidecar_falls_back_to_the_layout_online_selects(
    tmp_path, monkeypatch
):
    plans = _schedule()
    combos = _t2va_combos(plans)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans, entries=True, combos=combos)
    reference = _online(tmp_path)
    reference.build(plans, embed=_embed)
    # A format-3 file makes this rank start as an entry cache; rejected, every rank
    # builds the layout ONLINE=direct selects (per plan), so this one switches class.
    _warnings(monkeypatch)
    cache = _sidecar_first(
        tmp_path, _corrupt(sidecar, "entry_params", at=100), entries=True
    )
    assert type(cache) is MiniMaxH3AdalnCache and cache.path is None
    cache.build(plans, embed=_embed)
    assert _same(_slabs(cache, plans), _slabs(reference, plans))


def test_preflight_rejects_different_sidecars_on_different_ranks():
    everyone = [{"sidecar": "", "digest": "aaaa"}, {"sidecar": "", "digest": "bbbb"}]
    plan = adaln_cache._adaln_preflight(everyone, sidecar_configured=True)
    assert not plan.use_sidecar
    assert "different sidecars (rank 0: aaaa, rank 1: bbbb)" in plan.sidecar_problems[0]


@cuda
def test_sidecar_from_other_weights_falls_back(tmp_path, monkeypatch):
    plans = _schedule()
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans)
    assert read_safetensors_header(str(sidecar))[1]["source_sha256"]
    # The same variant and shapes, other weights: the sidecar's own checksums pass.
    other = tmp_path / "other"
    other.mkdir()
    _write_weights(other / "model.safetensors", seed=1)
    warned = _warnings(monkeypatch)
    cache = _sidecar_first(other, sidecar)
    assert cache.path is None and len(warned) == 1
    assert "exported from other weights" in warned[0]


@cuda
def test_sidecar_from_changed_projection_weights_falls_back(tmp_path, monkeypatch):
    """A merged LoRA changes adaln_proj weights and leaves biases and the time embedder alone."""
    from safetensors.torch import load_file

    plans = _schedule()
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans)
    tensors = load_file(str(tmp_path / "model.safetensors"))
    name = "blocks.1.adaln_proj.linear.weight"
    tensors[name] = tensors[name] + 0.01 * torch.randn_like(tensors[name])
    merged = tmp_path / "merged"
    merged.mkdir()
    save_file(tensors, merged / "model.safetensors")
    warned = _warnings(monkeypatch)
    cache = _sidecar_first(merged, sidecar)
    assert cache.path is None and "exported from other weights" in warned[0]
    # Without an online fallback (FSDP) the checkpoint still vouches for the sidecar.
    served = MiniMaxH3AdalnCache(
        _ARCH,
        path=str(sidecar),
        source_files=[str(merged / "model.safetensors")],
        model_variant="fl2va",
    )
    with pytest.raises(ValueError, match="exported from other weights"):
        served.load(torch.device("cuda"))


@cuda
def test_corrupt_unread_entry_rejects_the_sidecar_at_startup(tmp_path, monkeypatch):
    """An entry the load leaves out is still checked then, not on one rank mid-request."""
    plans = _schedule()
    combos = _t2va_combos(plans)
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct-entry")
    sidecar = _export_sidecar(tmp_path, monkeypatch, plans, entries=True, combos=combos)
    extents, metadata = read_safetensors_header(str(sidecar))
    used = json.loads(metadata["used_combos"])
    entry = extents["entry_params"]
    _, count, width, stride = entry.shape
    unused = next(
        (kind, p, j)
        for kind in range(3)
        for p in range(count)
        for j in range(plans[p].numel())
        if j * 3 + kind not in used[p]
    )
    kind, p, j = unused
    at = ((kind * count + p) * width + j) * stride * 2 + 10
    warned = _warnings(monkeypatch)
    cache = _sidecar_first(
        tmp_path, _corrupt(sidecar, "entry_params", at=at), entries=True
    )
    assert cache.path is None and len(warned) == 1
    assert f"(type {kind}, plan {p}, timestep {j}) fails its sha256" in warned[0]


@cuda
def test_warmup_does_not_take_the_export(tmp_path, monkeypatch):
    plans = _schedule()
    sidecar = tmp_path / "adaln-sidecar.safetensors"
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE", "direct")
    monkeypatch.setenv("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT", str(sidecar))
    cache = _online(tmp_path, variant="fl2va")
    cache.build(plans[:4], embed=_embed, exportable=False)  # a shorter warmup request
    assert not sidecar.exists()
    with pytest.raises(
        adaln_cache.MiniMaxH3AdalnExportFinished, match="sidecar written"
    ):
        cache.build(plans, embed=_embed)
    assert int(read_safetensors_header(str(sidecar))[1]["num_plans"]) == len(plans)
