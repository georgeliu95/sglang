# SPDX-License-Identifier: Apache-2.0
"""Precomputed AdaLN plan cache for the MiniMax H3 DiT."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
from collections import OrderedDict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Callable

import msgspec
import torch
import torch.nn as nn
from safetensors.torch import safe_open

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MiniMaxH3AdalnShare,
    MiniMaxH3DiTArchConfig,
    minimax_h3_adaln_options,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_tp_world_size,
    tensor_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_dp_world_size,
    get_tp_rank,
    get_world_group,
    model_parallel_is_initialized,
    world_group_is_initialized,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.host_memory_budget import (
    HOST_RESERVE_FRACTION,
    MIN_HOST_RESERVE_BYTES,
    host_memory_available_bytes,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_io import (
    StagedDirectReader,
    TensorExtent,
    index_safetensors,
    read_safetensors_header,
    read_small_tensor,
    write_aligned_safetensors,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_BF16_DTYPE = torch.bfloat16
_FP32_DTYPE = torch.float32

# The native adaln_proj tensor names the online rebuild streams; a checkpoint
# without them (Diffusers layout, quantized export) cannot serve as a rebuild
# source.
_NATIVE_ADALN_PROBE_KEY = "blocks.0.adaln_proj.linear.weight"


# A ref2va request carrying both a visual and an audio reference reaches four
# distinct timesteps in one step: video, audio, the imgvid condition and the
# audio reference. That is the widest case, so it is the default; a deployment
# serving only narrower tasks (t2va reaches 2, fl2va 3) can shrink the slab
# proportionally via --minimax-h3-adaln-plan-width.
MINIMAX_H3_ADALN_MAX_PLAN_WIDTH = 4


def _plan_key(timesteps: torch.Tensor) -> tuple[int, ...]:
    """One denoise step's unique timesteps as their exact fp32 bit patterns."""
    return tuple(
        struct.unpack("<I", struct.pack("<f", float(value)))[0]
        for value in timesteps.tolist()
    )


def native_adaln_weight_files(weights_path: str) -> list[str]:
    """Safetensors under ``weights_path`` usable as an online rebuild source.

    Returns [] when the directory holds no native-layout adaln tensors, so a
    caller retargeting the rebuild source can fail closed instead of deferring
    a KeyError to the next request.
    """
    import glob as _glob

    files = sorted(_glob.glob(os.path.join(weights_path, "*.safetensors")))
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as handle:
            if _NATIVE_ADALN_PROBE_KEY in handle.keys():
                return files
    return []


@contextmanager
def _fp32_gemm_guard(*, enabled: bool, device: torch.device):
    """Neighboring stages flip the process-global TF32 switches; without this
    an 'fp32' build silently becomes tf32-once."""
    if not enabled or device.type != "cuda":
        yield
        return
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    matmul_precision = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.set_float32_matmul_precision(matmul_precision)


class MiniMaxH3AdalnCacheStats(msgspec.Struct):
    gpu_hit_plans: int = 0
    host_hit_plans: int = 0
    built_plans: int = 0
    host_evicted_groups: int = 0
    host_pressure_skips: int = 0


class _HostPlan(msgspec.Struct):
    pages: list[int]
    refcount: int = 0


class MiniMaxH3AdalnHostTier:
    """Bounded pinned-host store of built AdaLN plans, group-LRU evicted.

    One page holds one (plan, timestep) entry: the 50-layer block params and
    the final-layer params packed back to back (~9.25 MiB at full size). A
    plan spans ``length`` pages that need not be contiguous; H2D swap-in is
    two copies per page. Groups (one request's full plan set) are the LRU and
    refcount unit because a rebuild pass streams every adaln_proj layer no
    matter how few plans it misses -- a partial host hit saves nothing, so
    admission and eviction are all-or-nothing per group.

    Rank determinism: capacity is MIN-reduced across ranks at construction and
    every state transition happens synchronously inside prepare, as a pure
    function of the (replica-broadcast) request stream. Any timing-based
    state flip here would desynchronize build()'s collectives across ranks.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        block_width: int,
        final_width: int,
        capacity_bytes: int,
        device: torch.device,
    ) -> None:
        self.block_numel = num_layers * block_width
        self.num_layers = num_layers
        self.block_width = block_width
        self.page_numel = self.block_numel + final_width
        page_bytes = self.page_numel * 2
        from sglang.multimodal_gen.runtime.managers.memory_managers import early_pinned

        reserved = early_pinned.take(
            early_pinned.ADALN_HOST_TIER,
            min(capacity_bytes, early_pinned.reserved_bytes(early_pinned.ADALN_HOST_TIER)),
        )
        if reserved is not None:
            # SGLANG_DIFFUSION_EARLY_PINNED: pinned at worker start in clean memory, sized from the same option.
            num_pages = min(capacity_bytes, reserved.numel()) // page_bytes
            self._slab = (
                reserved[: num_pages * page_bytes].view(_BF16_DTYPE).view(num_pages, self.page_numel)
            )
            self.pinned = True
        else:
            budget = _host_cache_budget_bytes()
            num_pages = max(0, min(capacity_bytes, budget)) // page_bytes
            self._slab, self.pinned, num_pages = _allocate_host_slab(
                num_pages=num_pages, page_numel=self.page_numel
            )
        num_pages = _all_ranks_min(num_pages)
        self.num_pages = num_pages
        self._free_pages = list(range(num_pages))
        self._plans: dict[tuple[int, ...], _HostPlan] = {}
        self._groups: OrderedDict[tuple[tuple[int, ...], ...], tuple] = OrderedDict()
        self._stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda" and self.pinned
            else None
        )
        self.stats: MiniMaxH3AdalnCacheStats | None = None
        logger.info(
            "MiniMax H3 AdaLN host tier: %d pages x %.2f MiB (%s)",
            num_pages,
            page_bytes / 2**20,
            "pinned" if self.pinned else "pageable",
        )

    def fence_prepare_start(self) -> None:
        if self._stream is None:
            return
        current = torch.cuda.current_stream()
        self._stream.wait_stream(current)
        current.wait_stream(self._stream)

    def fence_gpu_reads(self) -> None:
        if self._stream is None:
            return
        torch.cuda.current_stream().wait_stream(self._stream)

    def synchronize(self) -> None:
        if self._stream is not None:
            self._stream.synchronize()

    def has_all(self, keys) -> bool:
        return all(key in self._plans for key in keys)

    def register_group(self, *, group_key, keys) -> None:
        """Record (or refresh) a group whose plans are all resident already."""
        if group_key in self._groups:
            self._groups.move_to_end(group_key)
            return
        keys = tuple(keys)
        if not self.has_all(keys):
            # Some plans were never stored (host_pressure skip); nothing to pin.
            return
        for key in keys:
            self._plans[key].refcount += 1
        self._groups[group_key] = keys

    def copy_to_gpu(
        self,
        assignments: dict[tuple[int, ...], int],
        *,
        block_params: torch.Tensor,
        final_params: torch.Tensor,
    ) -> None:
        """H2D-copy each assigned plan's pages into its reserved slab slot.

        Runs on the tier's copy stream; the caller fences the compute stream
        afterwards (fence_gpu_reads) and only then flips plan_lengths.
        """
        with self._stream_ctx():
            for key, slot in assignments.items():
                for index, page in enumerate(self._plans[key].pages):
                    row = self._slab[page]
                    block_params[slot, index].copy_(
                        row[: self.block_numel].view(self.num_layers, self.block_width),
                        non_blocking=True,
                    )
                    final_params[slot, index].copy_(
                        row[self.block_numel :], non_blocking=True
                    )

    def store_group(
        self,
        *,
        group_key,
        entries: dict[tuple[int, ...], tuple[int, int]],
        block_params: torch.Tensor,
        final_params: torch.Tensor,
    ) -> None:
        """D2H-copy a freshly built group into host pages and commit it.

        ``entries`` maps each plan key to its (GPU slot, timestep count).
        Commits synchronously (the copies are waited on before the group
        becomes visible) so the resident set stays a deterministic function of
        the request stream on every rank. Over capacity the group is simply
        not cached; the next occurrence recomputes.
        """
        if group_key in self._groups:
            self._groups.move_to_end(group_key)
            return
        new_plans = {
            key: value for key, value in entries.items() if key not in self._plans
        }
        needed = sum(length for _, length in new_plans.values())
        if needed > self.num_pages:
            self._skip_for_pressure(group_key)
            return
        # Pin the shared plans first so evicting other groups cannot free them
        # (and then double-count them as new).
        for key in entries:
            if key in self._plans:
                self._plans[key].refcount += 1
        while needed > len(self._free_pages) and self._groups:
            self._evict_oldest_group()
        if needed > len(self._free_pages):
            for key in entries:
                if key in self._plans:
                    self._unpin(key)
            self._skip_for_pressure(group_key)
            return

        if self._stream is not None:
            # Order the D2H reads after the build's slab writes.
            self._stream.wait_stream(torch.cuda.current_stream())
        staged: dict[tuple[int, ...], _HostPlan] = {}
        with self._stream_ctx():
            for key, (slot, length) in new_plans.items():
                pages = [self._free_pages.pop() for _ in range(length)]
                for index, page in enumerate(pages):
                    row = self._slab[page]
                    row[: self.block_numel].view(
                        self.num_layers, self.block_width
                    ).copy_(block_params[slot, index], non_blocking=True)
                    row[self.block_numel :].copy_(
                        final_params[slot, index], non_blocking=True
                    )
                staged[key] = _HostPlan(pages=pages, refcount=1)
        self.synchronize()
        self._plans.update(staged)
        self._groups[group_key] = tuple(entries)

    def clear(self) -> None:
        self._plans.clear()
        self._groups.clear()
        self._free_pages = list(range(self.num_pages))

    def _stream_ctx(self):
        if self._stream is None:
            return nullcontext()
        return torch.cuda.stream(self._stream)

    def _unpin(self, key) -> None:
        plan = self._plans[key]
        plan.refcount -= 1
        if plan.refcount == 0:
            self._free_pages.extend(plan.pages)
            del self._plans[key]

    def _evict_oldest_group(self) -> None:
        _, keys = self._groups.popitem(last=False)
        for key in keys:
            self._unpin(key)
        if self.stats is not None:
            self.stats.host_evicted_groups += 1

    def _skip_for_pressure(self, group_key) -> None:
        if self.stats is not None:
            self.stats.host_pressure_skips += 1
        logger.debug(
            "MiniMax H3 AdaLN host tier: group of %d plan(s) skipped under "
            "memory pressure; it will recompute on its next occurrence",
            len(group_key),
        )


def _host_cache_budget_bytes() -> int:
    """Per-rank share of the host memory actually available right now.

    Co-located ranks each see the same free memory; without the split every
    rank would size its tier against all of it (the HiCache lesson), and the
    reserve mirrors HostPinBudget so this pinner honors the same headroom as
    every other one. Assumes single-node deployments when LOCAL_WORLD_SIZE is
    unset.
    """
    ranks = int(
        os.environ.get(
            "LOCAL_WORLD_SIZE",
            (
                torch.distributed.get_world_size()
                if torch.distributed.is_initialized()
                else 1
            ),
        )
    )
    available = host_memory_available_bytes()
    reserve = max(int(available * HOST_RESERVE_FRACTION), MIN_HOST_RESERVE_BYTES)
    return max(0, available - reserve) // max(1, ranks)


def _allocate_host_slab(
    *, num_pages: int, page_numel: int
) -> tuple[torch.Tensor, bool, int]:
    """Pinned slab, halving the page count on failure; pageable as last resort."""
    pages = num_pages
    while pages > 0:
        try:
            slab = torch.empty((pages, page_numel), dtype=_BF16_DTYPE, pin_memory=True)
            if pages < num_pages:
                logger.warning(
                    "MiniMax H3 AdaLN host tier shrank to %d of %d pages "
                    "(pinned allocation failures)",
                    pages,
                    num_pages,
                )
            return slab, True, pages
        except RuntimeError:
            pages //= 2
    if num_pages > 0:
        logger.warning(
            "MiniMax H3 AdaLN host tier could not pin any memory; falling "
            "back to pageable host memory (H2D copies run synchronously)"
        )
        return torch.empty((num_pages, page_numel), dtype=_BF16_DTYPE), False, num_pages
    return torch.empty((0, page_numel), dtype=_BF16_DTYPE), False, 0


def _all_ranks_min(value: int) -> int:
    """Every rank must run the same tier capacity or build()'s collectives
    desynchronize; MIN over the world group is the conservative agreement.

    The value is a host integer agreed once at load, so it goes over the world
    group's Gloo CPU group. A device all-reduce would connect the world group's
    NCCL communicator for this one integer, and with no GPUDirect RDMA (GB10)
    NCCL pins host staging buffers per connection for the process lifetime.
    """
    if not torch.distributed.is_initialized() or not world_group_is_initialized():
        return value
    if torch.distributed.get_world_size() == 1:
        return value
    probe = torch.tensor([value], dtype=torch.int64)
    torch.distributed.all_reduce(
        probe, op=torch.distributed.ReduceOp.MIN, group=get_world_group().cpu_group
    )
    return int(probe.item())


def _world_rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _parallel_sizes() -> tuple[int, int, int]:
    """(world size, data-parallel replicas, tensor-parallel size) of this process."""
    if not torch.distributed.is_initialized():
        return 1, 1, 1
    world = torch.distributed.get_world_size()
    dp = get_dp_world_size() if model_parallel_is_initialized() else 1
    return world, dp, get_tp_world_size()


def _gather_world(facts: dict) -> list[dict]:
    """Every rank's facts, the same list on every rank, over the world group's Gloo group."""
    if (
        not torch.distributed.is_initialized()
        or not world_group_is_initialized()
        or torch.distributed.get_world_size() == 1
    ):
        return [facts]
    everyone: list = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(
        everyone, facts, group=get_world_group().cpu_group
    )
    return everyone


# Rows of each adaln_proj weight in the source digest, as fractions of its rows.
_SOURCE_WEIGHT_ROWS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _adaln_source_digest(weight_files: list[str]) -> str | None:
    """What a sidecar's values derive from: a digest of the AdaLN inputs in a checkpoint.

    Every AdaLN bias and time-embedder tensor whole (about a dozen MiB), and a
    few rows of every adaln_proj weight (a merged LoRA or a fine-tune changes
    every row; hashing all 17 GiB would read the whole projection). None
    when the checkpoint has no native adaln_proj tensors to digest.
    """
    index = index_safetensors(list(weight_files))
    whole = sorted(
        name
        for name in index
        if name.endswith("adaln_proj.linear.bias") or name.startswith("time_embedder.")
    )
    sampled = sorted(
        name for name in index if name.endswith("adaln_proj.linear.weight")
    )
    if not sampled:
        return None
    digest = hashlib.sha256()

    def add(label: str, tensor: torch.Tensor) -> None:
        digest.update(label.encode())
        digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())

    for name in whole:
        add(name, read_small_tensor(index[name]))
    for name in sampled:
        extent = index[name]
        last = extent.shape[0] - 1
        for row in sorted({round(last * f) for f in _SOURCE_WEIGHT_ROWS}):
            add(f"{name}[{row}]", read_small_tensor(extent.rows(row, 1)))
    return digest.hexdigest()[:32]


def _sidecar_digest(path: str) -> str:
    """A short digest of a sidecar's header, which records its tensors' sha256: equal files, equal digests."""
    try:
        with open(path, "rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            if length > os.fstat(handle.fileno()).st_size - 8:
                return ""
            return hashlib.sha256(handle.read(length)).hexdigest()[:16]
    except (OSError, OverflowError, MemoryError, struct.error):
        return ""


def _world_problems(problem: BaseException | None) -> list[str]:
    """Every rank's problem ("rank r: ..."), the same list on every rank."""
    mine = "" if problem is None else f"{type(problem).__name__}: {problem}"
    everyone = _gather_world({"problem": mine})
    return [f"rank {r}: {f['problem']}" for r, f in enumerate(everyone) if f["problem"]]


def _agree_world(problem: BaseException | None, what: str) -> None:
    """Raise on every rank if any rank failed `what`, before the next collective."""
    failed = _world_problems(problem)
    if failed:
        raise RuntimeError(
            f"MiniMax H3 AdaLN: {what} failed on {'; '.join(failed)}"
        ) from problem


def agree_adaln_configuration(config: dict) -> None:
    """Refuse, on every rank alike, MiniMax H3 ranks whose AdaLN configuration differs.

    Every rank loading the DiT calls this before its weights load, with AdaLN
    configured or not: a rank that skips adaln_proj or refuses its own
    settings would otherwise leave the others waiting in a collective.
    """
    everyone = _gather_world({"config": config})
    names = sorted(set().union(*(facts["config"] for facts in everyone)))
    differing = {
        name: [facts["config"].get(name) for facts in everyone] for name in names
    }
    differing = {name: v for name, v in differing.items() if len(set(v)) > 1}
    if differing:
        raise ValueError(
            "MiniMax H3 AdaLN: the ranks are configured differently ("
            + "; ".join(
                f"{name}: " + ", ".join(f"rank {r} {v!r}" for r, v in enumerate(values))
                for name, values in differing.items()
            )
            + "); configure every node the same way"
        )


def _check_startup_agreement(everyone: list[dict]) -> None:
    """Refuse, on every rank alike, a startup in which a rank could not read its settings."""
    failed = [
        f"rank {r}: {error}"
        for r, facts in enumerate(everyone)
        for error in facts.get("errors", ())
    ]
    if failed:
        raise ValueError(
            f"MiniMax H3 AdaLN settings could not be read ({'; '.join(failed)})"
        )


@dataclass
class _AdalnStartup:
    """What every rank does at load, decided from every rank's facts."""

    use_sidecar: bool
    sidecar_problems: list[str]
    transport: str | None  # "rdma" or "gloo" for a shared build, None otherwise
    notes: list[str]

    def describe(self, path: str | None) -> str:
        parts = []
        if path is not None:
            parts.append(
                f"sidecar {path} on every rank"
                if self.use_sidecar
                else f"sidecar {path} not used ({'; '.join(self.sidecar_problems)})"
            )
        if not self.use_sidecar:
            parts.append(
                f"online build shared over {self.transport}"
                if self.transport
                else "online build per rank"
            )
        return "; ".join(parts + self.notes)


def _adaln_preflight(
    everyone: list[dict],
    *,
    share: MiniMaxH3AdalnShare,
    world: int,
    dp: int,
    tp: int,
    sidecar_configured: bool,
    can_build: bool,
) -> _AdalnStartup:
    """The load decisions from every rank's facts; a pure function, so every rank reaches the same ones.

    facts["sidecar"]: None (none configured), "" (loaded) or why it cannot be
    used; facts["rdma"]: None (not probed), "" (usable) or why not;
    facts["settings"]: the AdaLN settings the build's collectives depend on,
    which must be the same on every rank.
    """
    _check_startup_agreement(everyone)
    differing = {
        name: [facts.get("settings", {}).get(name) for facts in everyone]
        for name in everyone[0].get("settings", {})
    }
    differing = {name: v for name, v in differing.items() if len(set(v)) > 1}
    if differing:
        raise ValueError(
            "MiniMax H3 AdaLN: the ranks run with different settings ("
            + "; ".join(
                f"{name}: " + ", ".join(f"rank {r} {v!r}" for r, v in enumerate(values))
                for name, values in differing.items()
            )
            + "); set the same values on every node"
        )
    problems = [
        f"rank {rank}: {facts['sidecar'] or 'no sidecar path'}"
        for rank, facts in enumerate(everyone)
        if facts["sidecar"] != ""
    ]
    digests = {facts.get("digest") for facts in everyone if facts["sidecar"] == ""}
    if not problems and len(digests) > 1:
        problems = [
            "the ranks loaded different sidecars ("
            + ", ".join(
                f"rank {rank}: {facts.get('digest')}"
                for rank, facts in enumerate(everyone)
            )
            + ")"
        ]
    use_sidecar = sidecar_configured and not problems
    notes: list[str] = []
    transport = None
    if not use_sidecar and can_build and share is not MiniMaxH3AdalnShare.OFF:
        if world < 2:
            notes.append("not shared: one rank")
        elif dp > 1:
            notes.append(
                f"not shared: {dp} data-parallel replicas serve different requests, so "
                "each rank builds alone (a prebuilt sidecar needs no exchange)"
            )
        elif tp > 1:
            notes.append("not shared: tensor parallelism builds within its own group")
        elif share is MiniMaxH3AdalnShare.GLOO:
            transport = "gloo"
        else:
            missing = [
                f"rank {rank}: {facts['rdma']}"
                for rank, facts in enumerate(everyone)
                if facts["rdma"] != ""
            ]
            if not missing:
                transport = "rdma"
            elif share is MiniMaxH3AdalnShare.AUTO:
                transport = "gloo"
                notes.append(
                    "spark_rdma not available ("
                    + "; ".join(missing[:3])
                    + (f"; {len(missing) - 3} more ranks" if len(missing) > 3 else "")
                    + "), so layers go over Gloo"
                )
            else:
                raise ValueError(
                    "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SHARE=rdma, but spark_rdma is not "
                    f"available ({'; '.join(missing)}); set SHARE=auto (rdma where every "
                    "rank has it, else Gloo), gloo or off"
                )
    return _AdalnStartup(
        use_sidecar, problems if sidecar_configured else [], transport, notes
    )


class MiniMaxH3AdalnExportFinished(RuntimeError):
    """Ends an export run's request after the AdaLN build, on every rank.

    Raised rather than exiting the process: the request then fails with this
    message through the scheduler's ordinary error path, so the client (a
    harness, a CLI) gets an answer and shuts the ranks down as after any failed
    request. Exiting the scheduler process left rank 0's client waiting.
    """


class _SidecarIntegrityError(ValueError):
    """A sidecar tensor does not match its recorded sha256: never fall back to it."""


def _numerics_state() -> tuple:
    """Process-global switches that can change a GEMM's bits.

    A prefetched build computes the timestep embedding at request start, the
    serial build at denoise start; the two are interchangeable only when these
    switches agree at both points.
    """
    matmul = torch.backends.cuda.matmul
    return (
        matmul.allow_tf32,
        torch.get_float32_matmul_precision(),
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_fp16_reduced_precision_reduction,
    )


# Plans per batched GEMM for two-timestep plans, largest first. cuBLAS picks
# kernels by M; against the runtime's M == 2, M == 4/8/16/64/96 were found
# bit-identical and M == 32 not (see build()), so 16-plan batches are skipped.
_BATCHED_PLAN_COUNTS = (48, 32, 8, 4, 2, 1)

# The shared build's spark_rdma exchange needs ulysses_head_pipeline's collectives
# at this COLLECTIVES_VERSION or later (earlier builds hang in multi-peer
# collectives); an older or missing package means Gloo.
_RDMA_COLLECTIVES_VERSION = 2

# How to make a sidecar this server can load; appended to every "sidecar unusable"
# and "plan not covered" message.
ADALN_EXPORT_HINT = (
    "to export a sidecar for this checkpoint, model variant, numerics and schedule, run "
    "the server once with --minimax-h3-adaln-online, no sidecar path and "
    "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT=<new file> (its first request writes the "
    "file and ends with MiniMaxH3AdalnExportFinished before denoising), then set "
    "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_CACHE_PATH or --minimax-h3-adaln-cache-path to it"
)
_UNCOVERED = (
    "MiniMax H3 AdaLN cache does not cover the request timestep plan; "
    "a prebuilt sidecar only holds the schedules it was exported with ("
    + ADALN_EXPORT_HINT
    + ")"
)


def _drain(stream: torch.cuda.Stream) -> None:
    """Wait for work already queued on stream before a failed build gives its buffers back.

    A failure can leave copies into slots or out of pinned staging in flight;
    releasing those for the next build while they run would let them land in
    the next build's data. A CUDA error here is the one already being raised.
    """
    try:
        stream.synchronize()
    except Exception:
        pass


def _gemm_jobs(
    slots: list[tuple[int, int, torch.Tensor]], *, batched: bool
) -> list[list[tuple[int, int, torch.Tensor]]]:
    """Group plans into GEMMs: one per plan, or batches of two-timestep plans."""
    if not batched:
        return [[entry] for entry in slots]
    pairs = [entry for entry in slots if entry[1] == 2]
    jobs = [[entry] for entry in slots if entry[1] != 2]
    position = 0
    while position < len(pairs):
        remaining = len(pairs) - position
        count = next(n for n in _BATCHED_PLAN_COUNTS if n <= remaining)
        jobs.append(pairs[position : position + count])
        position += count
    return jobs


@dataclass
class _PendingBuild:
    """An online build running in the background since request start."""

    wanted: OrderedDict[tuple[int, ...], torch.Tensor]
    missing: dict[tuple[int, ...], torch.Tensor]
    assignments: dict[tuple[int, ...], int]
    slots: list[tuple[int, int, torch.Tensor]]
    numerics: tuple
    started: float
    thread: threading.Thread | None = None
    done: torch.cuda.Event | None = None
    error: BaseException | None = None
    report: dict = field(default_factory=dict)
    writes: dict | None = None
    shared: bool = False
    publication: object = None


class MiniMaxH3AdalnCache(nn.Module):
    """Precomputed AdaLN outputs for fixed FP32 timestep plans."""

    _FORMAT_VERSION = "2"
    plan_timesteps: torch.Tensor
    plan_lengths: torch.Tensor
    block_params: torch.Tensor
    final_params: torch.Tensor

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        *,
        path: str | None = None,
        model_variant: str | None = None,
        weight_files: list[str] | None = None,
        source_files: list[str] | None = None,
        max_plans: int = 64,
        max_plan_width: int = MINIMAX_H3_ADALN_MAX_PLAN_WIDTH,
        host_cache_bytes: int = 0,
        precision: str = "match",
    ) -> None:
        super().__init__()
        # To make the agreed online layout's cache if the startup decides on another class.
        self._arguments = (
            arch,
            dict(
                model_variant=model_variant,
                weight_files=weight_files,
                source_files=source_files,
                max_plans=max_plans,
                max_plan_width=max_plan_width,
                host_cache_bytes=host_cache_bytes,
                precision=precision,
            ),
        )
        if path is None and weight_files is None:
            raise ValueError(
                "MiniMax H3 AdaLN cache needs a prebuilt sidecar (path), the "
                "checkpoint to build from (weight_files), or both (the sidecar, "
                "with the online build as its fallback)"
            )
        if max_plans < 1:
            raise ValueError("MiniMax H3 AdaLN cache max_plans must be positive")
        if max_plan_width < 1:
            raise ValueError(
                "MiniMax H3 AdaLN cache max_plan_width must be positive; "
                "set --minimax-h3-adaln-plan-width to at least 1"
            )
        if precision not in ("match", "fp32"):
            raise ValueError(
                "MiniMax H3 AdaLN cache precision must be 'match' (bit-exact "
                f"with resident adaln_proj weights) or 'fp32', got {precision!r}"
            )
        self.path = path
        self.model_variant = model_variant
        self.weight_files = weight_files
        # The checkpoint a sidecar is checked against: the online build's own
        # weight_files, or (without an online fallback, as under FSDP) these.
        self.source_files = source_files
        self.max_plans = max_plans
        self.max_plan_width = max_plan_width
        self.num_layers = arch.num_layers
        self.hidden_size = arch.hidden_size
        self.block_width = 6 * MINIMAX_H3_ADALN_MODALITY_NUM * arch.hidden_size
        self.final_width = 2 * arch.hidden_size
        # Plan bit pattern -> slot, tracked on the host in LRU order (oldest
        # first). The rebuild path evicts per plan; a sidecar never evicts.
        self._slots: OrderedDict[tuple[int, ...], int] = OrderedDict()
        self._free_slots: list[int] = list(range(max_plans))
        self.host_cache_bytes = host_cache_bytes
        self.precision = precision
        # Constructed in load(): needs the device and the distributed runtime.
        self._host_tier: MiniMaxH3AdalnHostTier | None = None
        self.stats = MiniMaxH3AdalnCacheStats()
        self.rebuilds = 0
        self._step_block_params: tuple[tuple[torch.Tensor, ...], ...] | None = None
        # Direct online build (SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE=direct*):
        # a staging reader kept from load() so no pinned memory is allocated
        # while serving, and the checkpoint's tensor index.
        self._reader: StagedDirectReader | None = None
        self._weight_index: dict[str, TensorExtent] | None = None
        # None until the first batched build checked itself against per-plan GEMMs.
        self._batched_ok: bool | None = None
        self._pending: _PendingBuild | None = None
        self._exported = False
        self._source_digest: str | None = None
        # Shared build (SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SHARE, decided at load
        # for every rank alike): a Gloo group used only by the build, so its
        # broadcasts never interleave with another thread's collectives.
        self._share_group = None
        # Transport "rdma": the spark_rdma communicator the layers are broadcast
        # over (set up through the Gloo group), open only from load or a build's
        # exchange to the end of that build; _share_connect makes a new one.
        self._share_comm = None
        self._share_connect = None
        self._share_chunk = 0  # bytes per spark_rdma broadcast
        # Builds exchanging fewer bytes go over Gloo even with spark_rdma: below
        # it, connecting the communicator costs more than Gloo's slower copy.
        self._share_rdma_min = 0

    def _open_share(
        self, device: torch.device, transport: str, library: str | None
    ) -> None:
        """Set up the shared build the load preflight decided: its Gloo group and, for rdma, its communicator.

        new_group is collective; every rank reaches it because the preflight
        gave every rank the same decision. The communicator is connected here,
        at load, so the first build (for a single-schedule deployment the only
        one) registers no pinned memory under a request. Each build closes it
        once its layers are exchanged: while open it keeps one progress thread
        per peer polling and its registered staging pinned. A later build
        reconnects.
        """
        from datetime import timedelta

        from sglang.multimodal_gen import envs

        self._share_group = torch.distributed.new_group(
            backend="gloo", timeout=timedelta(seconds=300)
        )
        world = torch.distributed.get_world_size(self._share_group)
        if transport == "gloo":
            logger.info(
                "MiniMax H3 AdaLN shared build: ranks 1..%d read and project the layers, "
                "rank 0 only receives; layers broadcast over Gloo",
                world - 1,
            )
            return
        from ulysses_head_pipeline.spark_rdma import SparkCommunicator

        chunk = max(1, envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_CHUNK_MIB) << 20
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )

        def connect():
            with torch.cuda.device(index):
                return SparkCommunicator(
                    self._share_group,
                    chunk,
                    torch.uint8,
                    port=envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_PORT,
                    device=index,
                    library_path=library,
                )

        self._share_connect = connect
        self._share_chunk = chunk
        self._share_rdma_min = (
            max(0, envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_MIN_MIB) << 20
        )
        began = time.perf_counter()
        self._share_comm = connect()
        logger.info(
            "MiniMax H3 AdaLN shared build: ranks 1..%d read and project the layers, rank 0 "
            "only receives; layers broadcast over spark_rdma (%s, %d MiB per broadcast, "
            "%.0f MiB registered host staging while connected), connected in %.2f s; "
            "closed after each build",
            world - 1,
            self._share_comm.algorithm_for("broadcast"),
            chunk >> 20,
            2 * (world - 1) * chunk / 2**20,
            time.perf_counter() - began,
        )

    def _agree(
        self,
        problem: BaseException | None,
        what: str,
        *,
        stream: torch.cuda.Stream | None = None,
        payload: str = "",
    ) -> None:
        """A shared build's checkpoint: raise on every rank if any rank failed `what`.

        Without it one rank's failure (a read, the timestep embedding) leaves
        the others waiting in the exchange. Every rank of the build's group
        calls this at the same point; the problems travel over its Gloo group.
        payload: what this rank is about to exchange; ranks that disagree on it
        would exchange mismatched rows, so that stops the build and the sharing.
        """
        if self._share_group is None:  # stopped meanwhile (the prefetch thread failed)
            raise RuntimeError(
                f"MiniMax H3 AdaLN shared build: {what}: sharing was stopped"
            ) from problem
        mine = "" if problem is None else f"{type(problem).__name__}: {problem}"
        everyone = [("", "")] * torch.distributed.get_world_size(self._share_group)
        try:
            torch.distributed.all_gather_object(
                everyone, (mine, payload), group=self._share_group
            )
        except Exception as exc:
            if stream is not None:
                _drain(stream)  # the caller hands this build's slots back next
            self._stop_sharing(f"{what}: {type(exc).__name__}: {exc}")
            raise
        failed = [f"rank {r}: {why}" for r, (why, _) in enumerate(everyone) if why]
        if not failed and len({digest for _, digest in everyone}) > 1:
            self._stop_sharing(f"{what}: the ranks disagree on what to build")
            failed = ["the ranks disagree on what to build (sharing stopped)"]
        if failed:
            if stream is not None:
                _drain(stream)
            raise RuntimeError(
                f"MiniMax H3 AdaLN shared build: {what} failed on "
                f"{'; '.join(failed)}; no rank uses this build"
            ) from problem

    def _agree_branch(self, branch: str, missing=None, needs=None) -> None:
        """A shared build's first step for a request: every rank takes the same branch.

        branch: "hit", "host" (host tier swap-in), "build" or "skip" (no
        prefetch). The ranks normally hold identical tables, but a failure on
        one rank (a commit that ran out of memory, a host tier that skipped a
        store under memory pressure) can leave them apart, and a rank that finds
        everything while a peer builds would leave the peer waiting in the
        exchange. When the branches or the plans to build differ, sharing stops
        on every rank (each sees the same answers) and each continues alone.
        """
        work = [
            (key, None if needs is None else sorted(needs[key]))
            for key in (missing or {})
        ]
        mine = (branch, hashlib.sha256(repr(work).encode()).hexdigest()[:16])
        everyone = [("", "")] * torch.distributed.get_world_size(self._share_group)
        try:
            torch.distributed.all_gather_object(everyone, mine, group=self._share_group)
        except Exception as exc:
            self._stop_sharing(f"agreeing on the build: {type(exc).__name__}: {exc}")
            raise
        if len(set(everyone)) > 1:
            self._stop_sharing(
                "the ranks hold different AdaLN tables ("
                + ", ".join(f"rank {r}: {b}" for r, (b, _) in enumerate(everyone))
                + "), so each builds alone"
            )

    def _stop_sharing(self, why: str) -> None:
        """Build alone from now on, after the shared build's group failed or the ranks diverged.

        A peer that is still in a collective of this group gives up at the
        group's timeout and stops sharing too, so the ranks agree again with
        every rank building alone; the request that hit the failure fails.
        """
        if self._share_group is None:
            return
        logger.error(
            "MiniMax H3 AdaLN shared build stopped (%s); every later build is local",
            why,
        )
        comm, self._share_comm = self._share_comm, None
        self._share_connect = None
        self._share_group = None
        if comm is not None:
            try:
                comm.close()
            except Exception:
                pass

    @staticmethod
    def _prepare_rdma(world: int) -> tuple[str | None, str]:
        """(collectives library, "") when this rank can run the spark_rdma exchange, else (None, why not).

        spark_rdma comes from ulysses_head_pipeline, which a deployment may not
        ship; then, or on hardware without RoCE, the shared build uses Gloo.
        Builds before COLLECTIVES_VERSION 2 hang in multi-peer collectives.
        """
        import subprocess

        if world not in (2, 4, 8):
            return None, f"the exchange needs 2, 4 or 8 ranks, not {world}"
        try:
            from ulysses_head_pipeline import spark_rdma
        except Exception as exc:  # absent or broken package: Gloo instead
            return (
                None,
                f"ulysses_head_pipeline.spark_rdma does not import ({type(exc).__name__}: {exc})",
            )
        version = getattr(spark_rdma, "COLLECTIVES_VERSION", 1)
        if version < _RDMA_COLLECTIVES_VERSION:
            return None, (
                f"ulysses_head_pipeline.spark_rdma collectives version {version}, "
                f"need {_RDMA_COLLECTIVES_VERSION}"
            )
        try:
            from ulysses_head_pipeline.spark_rdma.transport import rdma_devices

            if not rdma_devices():
                return None, "no active RoCE device"
        except OSError as exc:
            return None, f"no RoCE device ({type(exc).__name__}: {exc})"
        # The native collectives are compiled with nvcc once per source revision;
        # keep them in a persistent cache when the process has one.
        directory = os.environ.get("SPARK_RDMA_BUILD_DIR") or (
            os.path.join(os.environ["XDG_CACHE_HOME"], "spark_rdma")
            if os.environ.get("XDG_CACHE_HOME")
            else None
        )
        try:
            return str(spark_rdma.build_collectives(directory)), ""
        except (OSError, subprocess.SubprocessError) as exc:
            return None, f"collectives build failed ({type(exc).__name__}: {exc})"

    def _direct_build(self, device: torch.device) -> bool:
        """Whether the online build reads with O_DIRECT (ONLINE=direct or direct-entry)."""
        return device.type == "cuda" and minimax_h3_adaln_options().direct

    @staticmethod
    def _staging_bytes() -> int:
        from sglang.multimodal_gen import envs

        return max(1, envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_STAGING_MIB) << 20

    def load(self, device: torch.device) -> MiniMaxH3AdalnCache:
        """Load the sidecar or set up the online build, decided alike on every rank; returns the cache to use.

        A startup preflight: each rank tries its own copy of the sidecar and,
        when the direct build is to be shared, whether spark_rdma can run here.
        One all_gather over the world group's Gloo group gives every rank the
        same facts, so every rank takes the same decisions (the sidecar on all
        ranks or on none; whether the build is shared, and over what) and the
        collectives that follow are entered by all. The online build is the
        sidecar's fallback, at startup only: a missing, mismatched or corrupt
        sidecar on any rank is not served, and every rank builds online
        instead, with a warning naming each rank's problem and how to export a
        sidecar; without a checkpoint to build from that is an error. A sidecar
        that loads drops the fallback: a plan it does not hold is an error.

        Every rank must load the same sidecar (compared by its header digest).
        The online fallback uses the layout SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE
        selects on every rank; a rank whose cache class was chosen from its own
        sidecar's format returns a new cache of the agreed class instead.
        """
        from sglang.multimodal_gen import envs

        world, dp, tp = _parallel_sizes()
        # Whatever a rank can get wrong on its own is gathered first and refused
        # on every rank alike: a rank raising here alone would leave the others
        # waiting in the gather.
        errors: list[str] = []
        options = None
        try:
            options = minimax_h3_adaln_options()
        except Exception as exc:
            errors.append(f"{exc}")
        limits = (self.max_plans, self.max_plan_width)
        configured = self.path is not None
        if configured:
            # Every read of this load (header, tensors, digest) opens the same file.
            self.path = os.path.realpath(self.path)
        digest = ""
        sidecar = None
        if configured:
            before = _sidecar_digest(self.path)
            sidecar = self._probe_sidecar(device)
            digest = _sidecar_digest(self.path)
            if sidecar == "" and digest != before:
                # Replaced while it loaded: the table may come from either file.
                sidecar = "the sidecar file changed while it was loading"
        can_build = (
            options is not None
            and self.weight_files is not None
            and self._direct_build(device)
        )
        library, rdma = None, None
        if (
            can_build
            and options.share in (MiniMaxH3AdalnShare.AUTO, MiniMaxH3AdalnShare.RDMA)
            and world > 1
            and dp == 1
            and tp == 1
        ):
            library, rdma = self._prepare_rdma(world)
        settings: dict = {}
        if options is not None:
            try:
                settings = self._startup_settings(options, limits)
            except Exception as exc:
                errors.append(f"{exc}")
        everyone = _gather_world(
            {
                "errors": errors,
                "sidecar": sidecar,
                "digest": digest,
                "rdma": rdma,
                "settings": settings,
            }
        )
        plan = _adaln_preflight(
            everyone,
            share=options.share if options is not None else MiniMaxH3AdalnShare.OFF,
            world=world,
            dp=dp,
            tp=tp,
            sidecar_configured=self.path is not None,
            can_build=can_build,
        )
        if _world_rank() == 0:
            logger.info(
                "MiniMax H3 AdaLN startup (%d ranks, dp %d, tp %d; ONLINE=%s, SHARE=%s): %s",
                world,
                dp,
                tp,
                options.online.value,
                options.share.value,
                plan.describe(self.path),
            )
        # Agreed alike from here on: every rank runs the same settings.
        if envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT and dp > 1:
            raise ValueError(
                f"SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT needs one data-parallel "
                f"replica, not {dp}: the export run's ranks meet at one barrier. Export "
                "once with dp 1; any dp can then serve the sidecar"
            )
        if plan.use_sidecar:
            self.weight_files = None  # sidecar-only from here on
            return self
        if options.entry and device.type != "cuda" and self.weight_files is not None:
            raise ValueError(
                "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE=direct-entry builds its table "
                f"on a CUDA device, and the AdaLN table's device is {device} (no CUDA "
                "device is visible); use ONLINE=checkpoint"
            )
        if options.direct and tp > 1 and self.weight_files is not None:
            # Agreed alike: tp and ONLINE are the same on every rank.
            raise ValueError(
                f"SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE={options.online.value} builds "
                f"with tensor parallelism 1 only (tp is {tp}): its ranks would need to "
                "agree on every local read before their gathers. Use ONLINE=checkpoint "
                "with tensor parallelism, or serve a sidecar"
                + (f" ({'; '.join(plan.sidecar_problems)})" if self.path else "")
            )
        if self.path is not None:
            # Loaded here but not on every rank, or failed here: start clean.
            self.max_plans, self.max_plan_width = limits
            self._forget_sidecar()
            problems = "; ".join(plan.sidecar_problems)
            if self.weight_files is None:
                raise ValueError(
                    f"MiniMax H3 AdaLN sidecar {self.path} cannot be used ({problems}); "
                    f"{ADALN_EXPORT_HINT}"
                )
            logger.warning(
                "MiniMax H3 AdaLN sidecar %s cannot be used (%s); building the AdaLN table "
                "online from the checkpoint instead, on every rank. %s",
                self.path,
                problems,
                ADALN_EXPORT_HINT[0].upper() + ADALN_EXPORT_HINT[1:],
            )
            self.path = None
        cache = self
        # Only a cache whose class came from its own sidecar's format can differ
        # from the agreed layout (the model chooses from ONLINE otherwise).
        if configured and isinstance(self, MiniMaxH3AdalnEntryCache) != options.entry:
            arch, arguments = self._arguments
            agreed = MiniMaxH3AdalnEntryCache if options.entry else MiniMaxH3AdalnCache
            cache = agreed(arch, **arguments)
        cache._load_online(
            device,
            transport=plan.transport,
            library=library,
            gloo_fallback=options.share is MiniMaxH3AdalnShare.AUTO,
        )
        return cache

    def _startup_settings(self, options, limits) -> dict:
        """The settings every rank's collectives depend on; they must agree across ranks."""
        from sglang.multimodal_gen import envs

        def number(name: str) -> int:
            try:
                return getattr(envs, name)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from None

        return {
            "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT set": bool(
                envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT
            ),
            "AdaLN precision (SGLANG_DIFFUSION_MINIMAX_H3_ADALN_FP32)": self.precision,
            "AdaLN GPU plans x plan width": limits,
            "AdaLN host tier bytes": self._arguments[1]["host_cache_bytes"],
            "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE": options.online.value,
            "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_SHARE": options.share.value,
            "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_STAGING_MIB": max(
                1, number("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_STAGING_MIB")
            ),
            "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_CHUNK_MIB": max(
                1, number("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_CHUNK_MIB")
            ),
            "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_PORT": number(
                "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_PORT"
            ),
            "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_MIN_MIB": max(
                0, number("SGLANG_DIFFUSION_MINIMAX_H3_ADALN_RDMA_MIN_MIB")
            ),
        }

    def _probe_sidecar(self, device: torch.device) -> str:
        """Load this rank's sidecar; "" when it loaded, else why not (it is never served)."""
        try:
            self._load_sidecar(device)
        except (
            Exception
        ) as exc:  # missing, mismatched, malformed, corrupt: all reported
            return f"{exc}" if str(exc) else type(exc).__name__
        return ""

    def _load_sidecar(self, device: torch.device) -> None:
        self._load_plan_sidecar(device)

    def _forget_sidecar(self) -> None:
        """Undo what a sidecar load set up, before the online build allocates.

        The table buffers go first, so the online table does not sit next to a
        discarded sidecar table in device memory.
        """
        self._buffers.clear()
        self._slots.clear()
        self._free_slots = list(range(self.max_plans))

    def _load_online(
        self,
        device: torch.device,
        *,
        transport: str | None = None,
        library: str | None = None,
        gloo_fallback: bool = False,
    ) -> None:
        # Local allocations first, agreed by every rank before the collectives
        # below (the host tier's size agreement, the shared build's group).
        problem = None
        try:
            self._allocate(device)
            if self._direct_build(device):
                # Allocated at load, with the rest of the long-lived memory,
                # rather than as pinned memory under a request.
                self._reader = StagedDirectReader(
                    chunk_bytes=self._staging_bytes(), device=device
                )
        except Exception as exc:
            problem = exc
        _agree_world(problem, "allocating the online AdaLN table")
        if self.host_cache_bytes > 0:
            self._host_tier = MiniMaxH3AdalnHostTier(
                num_layers=self.num_layers,
                block_width=self.block_width,
                final_width=self.final_width,
                capacity_bytes=self.host_cache_bytes,
                device=device,
            )
            self._host_tier.stats = self.stats
        if self._reader is not None:
            logger.info(
                "MiniMax H3 AdaLN online build: direct I/O with %.0f MiB pinned staging",
                self._reader.pinned_bytes / 2**20,
            )
            if transport is not None:
                problem = None
                try:
                    self._open_share(device, transport, library)
                except Exception as exc:
                    problem = exc
                failed = _world_problems(problem) if gloo_fallback else []
                if transport == "rdma" and failed:
                    # SHARE=auto: connecting can still fail after the probe (a port
                    # in use by another server); every rank moves to Gloo alike.
                    comm, self._share_comm = self._share_comm, None
                    self._share_connect, self._share_group = None, None
                    if comm is not None:
                        try:
                            comm.close()
                        except Exception:
                            pass
                    logger.warning(
                        "MiniMax H3 AdaLN shared build: spark_rdma could not connect "
                        "(%s); layers go over Gloo",
                        "; ".join(failed[:3]),
                    )
                    transport, problem = "gloo", None
                    try:
                        self._open_share(device, transport, None)
                    except Exception as exc:
                        problem = exc
                _agree_world(problem, f"setting up the shared build over {transport}")

    def _load_plan_sidecar(self, device: torch.device) -> None:
        if not os.path.isfile(self.path):
            raise ValueError(f"MiniMax H3 AdaLN cache does not exist: {self.path}")

        plan_timesteps, plan_lengths, block_params, final_params = self._read_sidecar(
            device
        )

        if (
            plan_timesteps.dtype != _FP32_DTYPE
            or plan_timesteps.ndim != 2
            or plan_lengths.dtype != torch.int64
            or plan_lengths.shape != (plan_timesteps.shape[0],)
            or (plan_lengths < 1).any()
            or (plan_lengths > plan_timesteps.shape[1]).any()
        ):
            raise ValueError("MiniMax H3 AdaLN cache has invalid timestep plans")
        if block_params.dtype != _BF16_DTYPE or block_params.shape != (
            plan_timesteps.shape[0],
            plan_timesteps.shape[1],
            self.num_layers,
            self.block_width,
        ):
            raise ValueError("MiniMax H3 AdaLN cache has invalid block_params")
        if final_params.dtype != _BF16_DTYPE or final_params.shape != (
            plan_timesteps.shape[0],
            plan_timesteps.shape[1],
            self.final_width,
        ):
            raise ValueError("MiniMax H3 AdaLN cache has invalid final_params")

        for slot in range(plan_timesteps.shape[0]):
            length = int(plan_lengths[slot])
            self._slots[_plan_key(plan_timesteps[slot, :length])] = slot

        # The 0.9-2.3 GiB slabs are derived data; keep them out of state_dict.
        self.register_buffer(
            "plan_timesteps", plan_timesteps.to(device), persistent=False
        )
        self.register_buffer("plan_lengths", plan_lengths.to(device), persistent=False)
        self.register_buffer("block_params", block_params.to(device), persistent=False)
        self.register_buffer("final_params", final_params.to(device), persistent=False)

    _SIDECAR_TENSORS = (
        "plan_timesteps",
        "plan_lengths",
        "block_params",
        "final_params",
    )

    def _check_sidecar_metadata(self, metadata: dict[str, str]) -> None:
        if metadata.get("format_version") != self._FORMAT_VERSION:
            raise ValueError(
                "MiniMax H3 AdaLN cache has an unsupported or missing format_version"
            )
        cache_variant = metadata.get("model_variant")
        if self.model_variant is not None and cache_variant != self.model_variant:
            raise ValueError(
                "MiniMax H3 AdaLN cache model_variant does not match the loaded "
                f"variant ({cache_variant!r} != {self.model_variant!r})"
            )
        self._check_sidecar_source(metadata)

    def _check_sidecar_source(self, metadata: dict[str, str]) -> None:
        """The sidecar must come from these weights, at this precision and tensor parallelism.

        Its sha256 values only vouch for its own bytes. Checked when the
        checkpoint is at hand (the online fallback's weight_files); sidecars
        exported before the source was recorded load with a warning.
        """
        recorded = metadata.get("source_sha256")
        if recorded is None:
            logger.warning(
                "MiniMax H3 AdaLN sidecar %s does not record the weights it was exported "
                "from; it cannot be checked against this checkpoint (re-export to record it)",
                self.path,
            )
            return
        precision = metadata.get("precision")
        if precision is not None and precision != self.precision:
            raise ValueError(
                f"the sidecar was built at precision {precision!r}, this server builds "
                f"{self.precision!r} (SGLANG_DIFFUSION_MINIMAX_H3_ADALN_FP32)"
            )
        tp = metadata.get("tp_size")
        if tp is not None and int(tp) != get_tp_world_size():
            raise ValueError(
                f"the sidecar was built at tensor parallelism {tp}, this server runs "
                f"{get_tp_world_size()} (the GEMM shapes, and so the bits, differ)"
            )
        files = (
            self.weight_files if self.weight_files is not None else self.source_files
        )
        if files is None:
            logger.warning(
                "MiniMax H3 AdaLN sidecar %s: no native-layout checkpoint to check it "
                "against (a Diffusers-layout checkpoint); make sure it was exported "
                "from these weights",
                self.path,
            )
            return
        if self._source_digest is None:
            self._source_digest = _adaln_source_digest(files)
        if self._source_digest is None:
            logger.warning(
                "MiniMax H3 AdaLN sidecar %s: the checkpoint has no native adaln_proj "
                "tensors to check it against",
                self.path,
            )
            return
        if recorded != self._source_digest:
            raise ValueError(
                "the sidecar was exported from other weights (AdaLN source digest "
                f"{recorded} != {self._source_digest} of this checkpoint)"
            )

    @staticmethod
    def _verify_sidecar_tensor(
        metadata: dict[str, str], name: str, tensor: torch.Tensor
    ) -> bool:
        """Check a CPU tensor against its recorded sha256; False when none is recorded."""
        expected = metadata.get(f"sha256.{name}")
        if expected is None:
            return False
        raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
        if hashlib.sha256(memoryview(raw)).hexdigest() != expected:
            raise _SidecarIntegrityError(
                f"MiniMax H3 AdaLN cache {name} fails its sha256"
            )
        return True

    def _read_sidecar(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        """plan_timesteps, plan_lengths (CPU) and the two slabs.

        With direct I/O the slabs stream into ``device`` memory through pinned
        staging and are checked against the sidecar's sha256 metadata on the
        way; otherwise they come through safetensors on the CPU.
        """
        from sglang.multimodal_gen import envs

        _, metadata = read_safetensors_header(self.path)
        self._check_sidecar_metadata(metadata)
        verify = envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_VERIFY
        if device.type == "cuda":
            try:
                return self._read_sidecar_direct(device, metadata, verify=verify)
            except _SidecarIntegrityError:
                raise
            except Exception as exc:
                logger.warning(
                    "MiniMax H3 AdaLN sidecar: direct I/O failed (%s); reading %s "
                    "through safetensors instead",
                    exc,
                    self.path,
                )
        with safe_open(self.path, framework="pt", device="cpu") as cache_file:
            tensors = tuple(
                cache_file.get_tensor(name) for name in self._SIDECAR_TENSORS
            )
        if verify:
            for name, tensor in zip(self._SIDECAR_TENSORS, tensors):
                self._verify_sidecar_tensor(metadata, name, tensor)
        return tensors

    def _read_sidecar_direct(
        self, device: torch.device, metadata: dict[str, str], *, verify: bool
    ) -> tuple[torch.Tensor, ...]:
        extents, _ = read_safetensors_header(self.path)
        missing = [name for name in self._SIDECAR_TENSORS if name not in extents]
        if missing:
            raise ValueError(f"MiniMax H3 AdaLN cache lacks {missing}")
        plan_timesteps = read_small_tensor(extents["plan_timesteps"])
        plan_lengths = read_small_tensor(extents["plan_lengths"])
        checked = 0
        if verify:
            checked += self._verify_sidecar_tensor(
                metadata, "plan_timesteps", plan_timesteps
            )
            checked += self._verify_sidecar_tensor(
                metadata, "plan_lengths", plan_lengths
            )
        slabs = {
            name: torch.empty(
                extents[name].shape, dtype=extents[name].dtype, device=device
            )
            for name in ("block_params", "final_params")
        }
        reader = StagedDirectReader(chunk_bytes=self._staging_bytes(), device=device)
        # The copy stream writes memory the current stream allocated.
        reader.stream.wait_stream(torch.cuda.current_stream(device))
        try:
            for name in ("block_params", "final_params"):
                extent = extents[name]
                slab = slabs[name]
                expected = metadata.get(f"sha256.{name}") if verify else None
                digest = hashlib.sha256() if expected is not None else None
                reader.read_into(
                    extent, slab.reshape(-1).view(torch.uint8), digest=digest
                )
                if digest is not None:
                    if digest.hexdigest() != expected:
                        raise _SidecarIntegrityError(
                            f"MiniMax H3 AdaLN cache {name} fails its sha256"
                        )
                    checked += 1
            torch.cuda.current_stream(device).wait_event(reader.record())
            logger.info(
                "MiniMax H3 AdaLN sidecar %s: %s through %.0f MiB pinned staging; "
                "sha256 checked for %d of 4 tensors",
                self.path,
                reader.stats.describe(),
                reader.pinned_bytes / 2**20,
                checked,
            )
        finally:
            reader.release()
        return (
            plan_timesteps,
            plan_lengths,
            slabs["block_params"],
            slabs["final_params"],
        )

    def _allocate(self, device: torch.device) -> None:
        """Empty slab for the rebuild path; its pointers must never move.

        ``plan_lengths`` starts at zero and that is what keeps unused slots out
        of ``lookup``: a real plan always has at least one timestep, so a zero
        length can never match. Breakable CUDA graph keys its replay signature
        on tensor pointers, so this is allocated once and only written in place.
        """
        width = self.max_plan_width
        self.register_buffer(
            "plan_timesteps",
            torch.zeros((self.max_plans, width), dtype=_FP32_DTYPE, device=device),
            persistent=False,
        )
        self.register_buffer(
            "plan_lengths",
            torch.zeros((self.max_plans,), dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "block_params",
            torch.zeros(
                (self.max_plans, width, self.num_layers, self.block_width),
                dtype=_BF16_DTYPE,
                device=device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "final_params",
            torch.zeros(
                (self.max_plans, width, self.final_width),
                dtype=_BF16_DTYPE,
                device=device,
            ),
            persistent=False,
        )
        logger.info(
            "MiniMax H3 AdaLN rebuild slab: %d plans x %d timesteps = %.2f GiB",
            self.max_plans,
            width,
            self.block_params.numel() * 2 / 2**30,
        )

    def build(
        self,
        step_timesteps: list[torch.Tensor],
        *,
        embed: Callable[[torch.Tensor], torch.Tensor],
        keys: list[tuple[int, ...]] | None = None,
        step_combos: list[frozenset[int]] | None = None,
        exportable: bool = True,
    ) -> None:
        """Fill every plan this request will look up, in one streaming pass.

        exportable: False for a warmup request, which an export run must not
        write out instead of the request it is meant for.

        Each plan keeps its own timestep count as the GEMM batch size, because
        cuBLAS selects kernels by shape and the selection is not monotonic in M:
        against the runtime's M == 2, results at M == 4/8/16/64/96 are
        bit-identical while M == 32 differs in 11760 of 96768 elements and
        M == 1 (the GEMV path the first denoise step takes) differs in 69.
        Rebuilding a plan at any other batch size silently perturbs the output.

        The pass reads all 50 adaln_proj layers regardless of how many plans are
        missing, so a request builds everything it needs before denoising rather
        than filling in step by step.
        """
        exporting = self._export_due(exportable)
        try:
            wanted = self._build_plans(
                step_timesteps, embed=embed, keys=keys, step_combos=step_combos
            )
        except Exception as exc:
            if not exporting:
                raise
            # Every rank of an export run meets in the export's gather; one whose
            # build failed must not leave the others waiting there.
            _agree_world(exc, "the export run's AdaLN build")
            raise
        if exporting:
            _agree_world(None, "the export run's AdaLN build")
            self._maybe_export(wanted)

    def _build_plans(
        self, step_timesteps, *, embed, keys, step_combos
    ) -> dict[tuple[int, ...], torch.Tensor]:
        """build() up to the export: makes the request's plans present; returns them by key."""
        if keys is None:
            keys = [_plan_key(timesteps) for timesteps in step_timesteps]
        # A build prefetched at request start lands first (or is dropped).
        self._finish_pending()
        wanted: dict[tuple[int, ...], torch.Tensor] = {}
        for key, timesteps in zip(keys, step_timesteps):
            wanted.setdefault(key, timesteps)
        needs = self._plan_needs(keys, step_combos, wanted)
        missing = self._missing_plans(wanted, needs)
        group_key = tuple(wanted)
        if self._share_group is not None:
            host = (
                bool(missing)
                and self._host_tier is not None
                and self._host_tier.has_all(missing)
            )
            self._agree_branch(
                "hit" if not missing else "host" if host else "build", missing, needs
            )
        if not missing:
            # A pure hit is still a use: without the touch, a hot schedule
            # keeps its build-time LRU stamp and gets evicted first.
            for key in wanted:
                self._slots.move_to_end(key)
            self.stats.gpu_hit_plans += len(wanted)
            if self._host_tier is not None:
                self._host_tier.register_group(group_key=group_key, keys=wanted)
            return wanted
        if len(wanted) > self.max_plans:
            raise ValueError(
                f"MiniMax H3 AdaLN rebuild needs {len(wanted)} plans but the "
                "slab holds "
                f"{self.max_plans}; raise SGLANG_DIFFUSION_MINIMAX_H3_ADALN_GPU_PLANS"
            )
        widest = max(timesteps.numel() for timesteps in wanted.values())
        if widest > self.max_plan_width:
            raise ValueError(
                f"MiniMax H3 AdaLN rebuild hit a {widest}-timestep plan but the "
                f"slab was allocated for {self.max_plan_width}; raise "
                "--minimax-h3-adaln-plan-width (t2va needs 2, fl2va 3, ref2va 4)"
            )
        self.stats.gpu_hit_plans += len(wanted) - len(missing)

        if self._host_tier is not None:
            # Order the tier's copy stream against everything the compute
            # stream still has queued (a failed request never drains it) and
            # vice versa, once per request, before any slot is touched.
            self._host_tier.fence_prepare_start()
            if self._host_tier.has_all(missing):
                self._swap_in_from_host(wanted=wanted, missing=missing)
                self._host_tier.register_group(group_key=group_key, keys=wanted)
                return wanted

        device = self.plan_lengths.device
        shared = self._reader is not None and self._share_group is not None
        pending_slots, slots, writes, publication = self._prepare_shared(
            shared,
            wanted=wanted,
            missing=missing,
            embed=embed,
            device=device,
            needs=needs,
        )

        # adaln_proj is a ColumnParallelLinear: each rank owns a slice of the
        # output features and all-gathers afterwards. The rebuild has to do the
        # same rather than read the full width in one go -- a sharded GEMM has a
        # different N, so cuBLAS picks a different kernel and the outputs stop
        # matching. It also cuts per-rank checkpoint reads to 1/tp.
        tp_size = get_tp_world_size()
        tp_rank = get_tp_rank() if tp_size > 1 else 0

        began = time.perf_counter()
        report: dict | None = None
        try:
            with _fp32_gemm_guard(enabled=self.precision == "fp32", device=device):
                if self._reader is not None:
                    after = torch.cuda.Event()
                    after.record(torch.cuda.current_stream(device))
                    done, report = self._project_plans_direct(
                        slots,
                        tp_size=tp_size,
                        tp_rank=tp_rank,
                        device=device,
                        after=after,
                        shared=shared,
                        writes=writes,
                    )
                    torch.cuda.current_stream(device).wait_event(done)
                    done.synchronize()
                else:
                    self._project_plans_from_checkpoint(
                        slots, tp_size=tp_size, tp_rank=tp_rank, device=device
                    )
        except BaseException:
            # The pending slots never became visible (their lengths stayed
            # zero); hand them back so a retry does not leak capacity.
            self._release(pending_slots, writes)
            raise

        self._commit(
            wanted=wanted,
            missing=missing,
            assignments=pending_slots,
            slots=slots,
            writes=writes,
            publication=publication,
        )
        if report is not None:
            logger.info(
                "MiniMax H3 AdaLN build at denoise start: %d plan(s) in %.2f s; %s",
                len(missing),
                time.perf_counter() - began,
                self._describe_build(report),
            )
        return wanted

    def _prepare_shared(self, shared: bool, **kwargs):
        """_prepare_slots plus, for a shared build, its publication and every rank's agreement that both worked.

        Returns _prepare_slots' result and the prepared publication (None: _commit prepares it).
        """
        if not shared:
            return (*self._prepare_slots(**kwargs), None)
        prepared, problem, payload, publication = None, None, "", None
        try:
            prepared = self._prepare_slots(**kwargs)
            _, slots, writes = prepared
            # Allocated now, so a rank that cannot publish says so before any
            # rank exchanges and commits.
            publication = self._prepare_publication(writes)
            # The logical work list: which plans, and for the entry layout which
            # (timestep, token type) pairs, in request order. Ranks that differ
            # here (after a divergence) would exchange mismatched rows.
            logical = [
                (
                    key,
                    length,
                    sorted((j, k) for j, k, _ in (writes or {}).get(slot, ())),
                )
                for key, (slot, length, _) in zip(kwargs["missing"], slots)
            ]
            payload = hashlib.sha256(repr(logical).encode()).hexdigest()[:16]
        except Exception as exc:  # agreed below, so no rank enters the exchange alone
            problem = exc
        try:
            self._agree(problem, "preparing the build", payload=payload)
        except BaseException:
            if prepared is not None:
                self._release(prepared[0], prepared[2])
            raise
        return (*prepared, publication)

    def _prepare_slots(
        self,
        *,
        wanted: dict[tuple[int, ...], torch.Tensor],
        missing: dict[tuple[int, ...], torch.Tensor],
        embed: Callable[[torch.Tensor], torch.Tensor],
        device: torch.device,
        needs: dict[tuple[int, ...], frozenset[int]] | None = None,
    ) -> tuple[
        dict[tuple[int, ...], int], list[tuple[int, int, torch.Tensor]], dict | None
    ]:
        """Reserve hidden slots for the missing plans and embed their timesteps.

        Returns the new slot assignments, (slot, length, input) per plan to
        project, and the layout's pending writes (None for the plan slab).
        """
        assignments = self._allocate_slots(wanted=wanted, missing=missing)
        slots = []
        try:
            for key, timesteps in missing.items():
                slot = assignments[key]
                adaln_input = embed(timesteps.to(device))
                if self.precision == "fp32":
                    # Compute the projections in fp32 once; the slab stays bf16.
                    adaln_input = adaln_input.float()
                slots.append((slot, timesteps.numel(), adaln_input))
                self.plan_timesteps[slot, : timesteps.numel()] = timesteps.to(device)
        except BaseException:
            self._free_slots.extend(assignments.values())
            raise
        return assignments, slots, None

    # Layout hooks; the plan slab keeps every type of every plan it holds.
    def _plan_needs(self, keys, step_combos, wanted):
        return None

    def _missing_plans(self, wanted, needs):
        return {k: v for k, v in wanted.items() if k not in self._slots}

    def _release(self, assignments: dict[tuple[int, ...], int], writes) -> None:
        self._free_slots.extend(assignments.values())

    def _job_maps(self, jobs, writes, device):
        return [None] * len(jobs)

    def _on_evict(self, slot: int) -> None:
        pass

    def _store_block(self, layer: int, job, out: torch.Tensor, job_map) -> None:
        row = 0
        for slot, length, _ in job:
            self.block_params[slot, :length, layer] = out[row : row + length]
            row += length

    def _commit(
        self,
        *,
        wanted: dict[tuple[int, ...], torch.Tensor],
        missing: dict[tuple[int, ...], torch.Tensor],
        assignments: dict[tuple[int, ...], int],
        slots: list[tuple[int, int, torch.Tensor]],
        writes=None,
        publication=None,
    ) -> None:
        """Make freshly projected plans visible (lengths last) and back them up.

        Whatever publishing allocates comes first (or was prepared by the
        caller); if that fails nothing is visible yet, and the reservations go
        back.
        """
        if publication is None:
            try:
                publication = self._prepare_publication(writes)
            except BaseException:
                self._release(assignments, writes)
                raise
        for slot, length, _ in slots:
            self.plan_lengths[slot] = length
        # Commit host metadata only after every layer has been written. If a
        # checkpoint read or projection raises, the zero-length slots remain
        # invisible and a later request can retry the rebuild.
        self._slots.update(assignments)
        self.rebuilds += 1
        self.stats.built_plans += len(missing)
        logger.debug(
            "MiniMax H3 AdaLN: rebuilt %d plan(s), %d/%d resident, pass #%d",
            len(missing),
            len(self._slots),
            self.max_plans,
            self.rebuilds,
        )
        if self._host_tier is not None:
            self._host_tier.store_group(
                group_key=tuple(wanted),
                entries={
                    key: (self._slots[key], wanted[key].numel()) for key in wanted
                },
                block_params=self.block_params,
                final_params=self.final_params,
            )
        self._publish(publication)

    # Layout hooks around _commit; the plan slab publishes through its lengths.
    def _prepare_publication(self, writes):
        return None

    def _publish(self, publication) -> None:
        pass

    @staticmethod
    def _describe_build(report: dict) -> str:
        text = (
            f"projected {report['layers']} layers, read {report['read']}; "
            f"{report['gemms']} GEMM(s) per layer"
            f"{' (batched, checked bit-exact)' if report['batched'] else ''}"
        )
        if report.get("exchange"):
            text += f"; {report['exchange']}"
        return text

    # -- direct-I/O build pipeline ---------------------------------------------------------------

    def _project_plans_direct(
        self,
        slots: list[tuple[int, int, torch.Tensor]],
        *,
        tp_size: int,
        tp_rank: int,
        device: torch.device,
        after: torch.cuda.Event | None,
        shared: bool = False,
        writes=None,
    ) -> tuple[torch.cuda.Event, dict]:
        """_project_plans_from_checkpoint as a two-stage pipeline.

        Layer k+1's weight streams from the checkpoint (O_DIRECT -> pinned
        staging -> copy engine) into one of two device buffers while layer k's
        projections run on a compute stream. Only device work is queued;
        returns the event after the last slab write.
        """
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_io import (
            ReadStats,
        )

        reader = self._reader
        assert reader is not None
        compute = torch.cuda.Stream(device=device)
        if after is not None:
            compute.wait_event(after)

        # Shared build: layers go round-robin to ranks 1..N-1 and every layer
        # is then broadcast, so rank 0 (the single-copy text encoder, busy on
        # its own drive) reads no weights. GEMM shapes are unchanged, so each
        # layer's rows are the bits the local build would produce.
        count = self.num_layers + 1  # every block, then the final layer
        group = self._share_group if shared else None
        owners: list[int] | None = None
        if group is not None:
            world = torch.distributed.get_world_size(group)
            rank = torch.distributed.get_rank(group)
            builders = list(range(1, world))
            owners = [builders[i % len(builders)] for i in range(count)]
            mine = [i for i in range(count) if owners[i] == rank]
        else:
            mine = list(range(count))

        layers: list[tuple[TensorExtent, TensorExtent, int | None]] = []
        jobs: list = []
        batched = self._batched_ok is not False
        problem = None
        prepared = None
        try:
            if self._weight_index is None:
                self._weight_index = index_safetensors(list(self.weight_files))
            index = self._weight_index
            reader.stats = ReadStats()

            def shard(name: str, out_features: int) -> TensorExtent:
                extent = index[name]
                if tp_size == 1:
                    return extent
                rows = out_features // tp_size
                return extent.rows(tp_rank * rows, rows)

            for layer in range(self.num_layers):
                prefix = f"blocks.{layer}.adaln_proj.linear"
                layers.append(
                    (
                        shard(f"{prefix}.weight", self.block_width),
                        shard(f"{prefix}.bias", self.block_width),
                        layer,
                    )
                )
            prefix = "final_layer.adaln_proj.linear"
            layers.append(
                (
                    shard(f"{prefix}.weight", self.final_width),
                    shard(f"{prefix}.bias", self.final_width),
                    None,
                )
            )

            weights: list[torch.Tensor] = []
            biases: list[torch.Tensor] = []
            if mine:
                weight_bytes = max(layers[i][0].nbytes for i in mine)
                bias_bytes = max(layers[i][1].nbytes for i in mine)
                # Written by the reader's copy stream, so allocated from its pool:
                # no block another stream still uses (the main thread keeps
                # freeing while a prefetch runs) is handed out under the copies.
                with torch.cuda.stream(reader.stream):
                    weights = [
                        torch.empty(weight_bytes, dtype=torch.uint8, device=device)
                        for _ in range(2)
                    ]
                    biases = [
                        torch.empty(bias_bytes, dtype=torch.uint8, device=device)
                        for _ in range(2)
                    ]
            for buffer in weights + biases:
                buffer.record_stream(compute)
                buffer.record_stream(reader.stream)
            for _, _, adaln_input in slots:
                adaln_input.record_stream(compute)

            # The direct modes batch same-width plans where cuBLAS gives the
            # per-plan bits, checked on the first block layer of every build
            # (_check_batched). The final projection has another width, so
            # cuBLAS may pick another kernel there: it always runs per plan.
            plain = _gemm_jobs(slots, batched=False)
            jobs = _gemm_jobs(slots, batched=batched)
            with torch.cuda.stream(compute):
                plain_inputs = [job[0][2] for job in plain]
                plain_maps = self._job_maps(plain, writes, device)
                if any(len(job) > 1 for job in jobs):
                    inputs = [
                        torch.cat([entry[2] for entry in job])
                        if len(job) > 1
                        else job[0][2]
                        for job in jobs
                    ]
                    maps = self._job_maps(jobs, writes, device)
                else:
                    jobs, inputs, maps = plain, plain_inputs, plain_maps

            consumed: list[torch.cuda.Event | None] = [None, None]

            def load(position: int, buffer: int) -> torch.cuda.Event:
                weight, bias, _ = layers[position]
                pending = consumed[buffer]
                if pending is not None:
                    pending.synchronize()  # projections are done with this buffer
                reader.read_into(weight, weights[buffer][: weight.nbytes])
                reader.read_into(bias, biases[buffer][: bias.nbytes])
                return reader.record()

            def typed(buffer: torch.Tensor, extent: TensorExtent) -> torch.Tensor:
                tensor = buffer[: extent.nbytes].view(extent.dtype).view(extent.shape)
                return tensor.float() if self.precision == "fp32" else tensor

            checked = False
            if mine:
                ready = load(mine[0], 0)
            for order, position in enumerate(mine):
                weight_extent, bias_extent, layer = layers[position]
                buffer = order % 2
                compute.wait_event(ready)
                with torch.cuda.stream(compute):
                    weight = typed(weights[buffer], weight_extent)
                    bias = typed(biases[buffer], bias_extent)
                    if layer is None:
                        self._project_layer(
                            layer,
                            plain,
                            plain_inputs,
                            weight,
                            bias,
                            tp_size,
                            plain_maps,
                        )
                    else:
                        if not checked and jobs is not plain:
                            checked = True
                            if not self._check_batched(
                                jobs, inputs, weight, bias, tp_size
                            ):
                                batched = False
                                jobs, inputs, maps = plain, plain_inputs, plain_maps
                        self._project_layer(
                            layer, jobs, inputs, weight, bias, tp_size, maps
                        )
                    event = torch.cuda.Event()
                    event.record(compute)
                    consumed[buffer] = event
                if order + 1 < len(mine):
                    ready = load(mine[order + 1], (order + 1) % 2)
            if group is not None:
                # Before the agreement below, so a rank that cannot allocate the
                # exchange's buffers says so there (see _prepare_exchange).
                with torch.cuda.stream(compute):
                    prepared = self._prepare_exchange(layers, slots, device, writes)
        except Exception as exc:
            # Queued reads and projections may still write into slots and
            # staging the caller is about to hand back.
            _drain(compute)
            _drain(reader.stream)
            if group is None:
                raise
            problem = exc  # agreed below, before any rank enters the exchange
        exchange = None
        if group is not None:
            self._agree(problem, "projecting this rank's layers", stream=compute)
            exchange = self._exchange_layers(layers, owners, compute, prepared)
        try:
            done = torch.cuda.Event()
            done.record(compute)
        except BaseException:
            _drain(compute)
            _drain(reader.stream)
            raise
        report = {
            "read": reader.stats.describe(),
            "gemms": len(jobs),
            "batched": batched and any(len(job) > 1 for job in jobs),
            "layers": f"{len(mine)} of {count}",
            "exchange": exchange,
        }
        return done, report

    def _exchange_views(self, slots, device, writes):
        """How one layer of this build travels: (spec, read, write, label).

        spec(layer) gives the moved rows' (shape, dtype); read(layer, out)
        gathers them on the builder's GPU into the bytes out; write(layer,
        data) stores them on the others. Here: the plan slab's slots. Every
        rank assigns identical slots, having served identical requests.
        """
        index = torch.tensor(
            [slot for slot, _, _ in slots], dtype=torch.int64, device=device
        )
        width = max(length for _, length, _ in slots)

        def spec(layer):
            columns = self.final_width if layer is None else self.block_width
            return (len(slots), width, columns), self.block_params.dtype

        def read(layer, out):
            shape, dtype = spec(layer)
            table = (
                self.final_params[:, :width]
                if layer is None
                else self.block_params[:, :width, layer]
            )
            torch.index_select(table, 0, index, out=out.view(dtype).view(shape))

        def write(layer, data):
            if layer is None:
                self.final_params[index, :width] = data
            else:
                self.block_params[index, :width, layer] = data

        return spec, read, write, ""

    def _prepare_exchange(self, layers, slots, device, writes):
        """What the layer exchange allocates, set up before the ranks agree to start it.

        The rows' views and one device buffer that holds any layer (for
        spark_rdma a whole number of broadcast pieces), reused layer after
        layer: every copy through it runs on the compute stream, in order. A
        rank that cannot allocate them says so in the agreement instead of
        failing alone inside the exchange, where its peers would wait for it.
        """
        spec, read, write, label = self._exchange_views(slots, device, writes)
        sizes = []
        for _, _, layer in layers:
            shape, dtype = spec(layer)
            elements = 1
            for extent in shape:
                elements *= extent
            sizes.append(elements * dtype.itemsize)
        # The same choice on every rank: the sizes follow from the agreed plans.
        rdma = self._share_connect is not None and sum(sizes) >= self._share_rdma_min
        largest = max(sizes, default=0)
        if rdma:
            largest = -(-largest // self._share_chunk) * self._share_chunk
        buffer = torch.empty(largest, dtype=torch.uint8, device=device)
        return spec, read, write, label, sizes, buffer, rdma

    def _exchange_layers(
        self,
        layers: list[tuple[TensorExtent, TensorExtent, int | None]],
        owners: list[int],
        compute: torch.cuda.Stream,
        prepared,
    ) -> str:
        """Broadcast every layer's freshly built rows from the rank that built it.

        Any failure here (a reconnect, a broadcast, the closing barrier) may
        leave peers inside a collective of the group, so this rank stops
        sharing for good after draining its queued copies (see _stop_sharing).
        """
        spec, read, write, label, sizes, buffer, rdma = prepared
        began = time.perf_counter()
        connected = ""
        try:
            compute.synchronize()  # this rank's layers are in the table
            if rdma:
                if self._share_comm is None:  # closed after the previous build
                    self._share_comm = self._share_connect()
                    connected = f", reconnected in {time.perf_counter() - began:.2f} s"
                self._broadcast_rdma(
                    layers, owners, sizes, spec, read, write, compute, buffer
                )
                self._close_share_comm(agreed=True)
                how = "spark_rdma"
            else:
                self._broadcast_gloo(
                    layers, owners, sizes, spec, read, write, compute, buffer
                )
                how = "Gloo"
                if self._share_connect is not None:
                    how += (
                        f" (under the {self._share_rdma_min >> 20} MiB spark_rdma "
                        "threshold)"
                    )
                    # Still open since load: closed as after any build, so no
                    # progress thread polls while denoising.
                    self._close_share_comm(agreed=True)
        except BaseException as exc:
            _drain(compute)
            self._stop_sharing(f"layer exchange: {type(exc).__name__}: {exc}")
            raise
        seconds = time.perf_counter() - began
        return (
            f"{len(layers)} layers ({sum(sizes) / 2**30:.2f} GiB{label}) "
            f"exchanged over {how} in {seconds:.2f} s{connected}"
        )

    def _close_share_comm(self, *, agreed: bool) -> None:
        """Close the RDMA communicator after a build: its progress threads stop, its staging unpins.

        After a completed exchange every rank first passes the Gloo group, so no
        rank tears down queue pairs a peer is still using. After a failure the
        close is local (peers may never arrive); the next build runs locally.
        """
        comm = self._share_comm
        if comm is None:
            return
        if agreed:
            torch.distributed.barrier(group=self._share_group)
        self._share_comm = None
        comm.close()

    def _broadcast_rdma(
        self, layers, owners, sizes, spec, read, write, compute, buffer
    ) -> None:
        """spark_rdma broadcasts, all stream-ordered on the compute stream.

        The builder gathers a layer's rows into the exchange buffer, the buffer
        is broadcast in place in fixed-size pieces (the communicator's prepared
        count; the tail piece carries padding), and the others scatter it into
        their table. One host wait at the end surfaces transport errors.
        """
        comm = self._share_comm
        chunk = comm.logical_elements
        if buffer.numel() % chunk:
            raise RuntimeError(
                f"MiniMax H3 AdaLN exchange buffer of {buffer.numel()} bytes is not "
                f"a whole number of {chunk}-byte broadcasts"
            )
        with torch.cuda.stream(compute):
            for position, (_, _, layer) in enumerate(layers):
                nbytes = sizes[position]
                if nbytes == 0:
                    continue
                src = owners[position]
                if comm.rank == src:
                    read(layer, buffer[:nbytes])
                for offset in range(0, nbytes, chunk):
                    piece = buffer[offset : offset + chunk]
                    comm.broadcast(piece, piece, root=src)
                if comm.rank != src:
                    shape, dtype = spec(layer)
                    write(layer, buffer[:nbytes].view(dtype).view(shape))
        comm.wait()
        compute.synchronize()

    def _broadcast_gloo(
        self, layers, owners, sizes, spec, read, write, compute, buffer
    ) -> None:
        """Gloo broadcasts of CPU tensors through the reader's pinned staging.

        A layer goes in pieces of one staging buffer (a layer can be larger
        than one): the builder copies a piece D2H, broadcasts it, the others
        copy it H2D into the exchange buffer and store the layer once it is
        complete. The two staging buffers alternate, so a piece's H2D overlaps
        the next broadcast.
        """
        group = self._share_group
        rank = torch.distributed.get_rank(group)
        staging = self._reader.staging_buffers()
        piece_bytes = min(buffer.numel() for buffer in staging)
        pending: list[torch.cuda.Event | None] = [None] * len(staging)
        step = 0
        for position, (_, _, layer) in enumerate(layers):
            nbytes = sizes[position]
            if nbytes == 0:
                continue
            src = owners[position]
            rows = buffer[:nbytes]
            if rank == src:
                with torch.cuda.stream(compute):
                    read(layer, rows)
            for start in range(0, nbytes, piece_bytes):
                count = min(piece_bytes, nbytes - start)
                which = step % len(staging)
                step += 1
                if pending[which] is not None:
                    pending[which].synchronize()  # the previous H2D out of it is done
                view = staging[which][:count]
                if rank == src:
                    with torch.cuda.stream(compute):
                        view.copy_(rows[start : start + count], non_blocking=True)
                    compute.synchronize()
                torch.distributed.broadcast(view, src=src, group=group)
                if rank != src:
                    with torch.cuda.stream(compute):
                        rows[start : start + count].copy_(view, non_blocking=True)
                        event = torch.cuda.Event()
                        event.record(compute)
                        pending[which] = event
            if rank != src:
                shape, dtype = spec(layer)
                with torch.cuda.stream(compute):
                    write(layer, rows.view(dtype).view(shape))

    @staticmethod
    def _project(
        adaln_input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        tp_size: int,
    ) -> torch.Tensor:
        out = nn.functional.linear(adaln_input, weight, bias)
        return tensor_model_parallel_all_gather(out) if tp_size > 1 else out

    def _project_layer(
        self,
        layer: int | None,
        jobs: list[list[tuple[int, int, torch.Tensor]]],
        inputs: list[torch.Tensor],
        weight: torch.Tensor,
        bias: torch.Tensor,
        tp_size: int,
        maps=None,
    ) -> None:
        if maps is None:
            maps = [None] * len(jobs)
        for job, adaln_input, job_map in zip(jobs, inputs, maps):
            out = self._project(adaln_input, weight, bias, tp_size)
            if layer is not None:
                self._store_block(layer, job, out, job_map)
                continue
            row = 0
            for slot, length, _ in job:
                self.final_params[slot, :length] = out[row : row + length]
                row += length

    def _check_batched(
        self,
        jobs: list[list[tuple[int, int, torch.Tensor]]],
        inputs: list[torch.Tensor],
        weight: torch.Tensor,
        bias: torch.Tensor,
        tp_size: int,
    ) -> bool:
        """Every batched GEMM must reproduce the per-plan GEMM bit for bit.

        Checked on the first layer of every build with that build's real
        inputs; the remaining layers share the shapes, hence the kernels.
        """
        for job, adaln_input in zip(jobs, inputs):
            if len(job) < 2:
                continue
            batched = self._project(adaln_input, weight, bias, tp_size)
            row = 0
            for _, length, single_input in job:
                single = self._project(single_input, weight, bias, tp_size)
                if not torch.equal(batched[row : row + length], single):
                    differing = int((batched[row : row + length] != single).sum())
                    logger.warning(
                        "MiniMax H3 AdaLN: a %d-row batched GEMM differs from the "
                        "per-plan GEMM in %d elements; building per plan",
                        adaln_input.shape[0],
                        differing,
                    )
                    self._batched_ok = False
                    return False
                row += length
        self._batched_ok = True
        return True

    # -- prefetch at request start -----------------------------------------------------------------

    def start_build(
        self,
        step_timesteps: list[torch.Tensor],
        *,
        embed: Callable[[torch.Tensor], torch.Tensor],
        keys: list[tuple[int, ...]] | None = None,
        step_combos: list[frozenset[int]] | None = None,
    ) -> bool:
        """Begin building a request's plans in the background; build() joins it.

        Only the direct-I/O path prefetches, only at tp 1 (no collectives off
        the main thread) and only in 'match' precision (the fp32 guard flips
        process-global switches). The embedding runs here, on the calling
        thread, under the switches recorded for build() to compare against.
        Returns False when nothing was started.
        """
        if (
            self._pending is not None
            or self.weight_files is None
            or self._reader is None
        ):
            return False
        if self.precision != "match" or get_tp_world_size() > 1:
            return False
        if keys is None:
            keys = [_plan_key(timesteps) for timesteps in step_timesteps]
        wanted: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
        for key, timesteps in zip(keys, step_timesteps):
            wanted.setdefault(key, timesteps)
        needs = self._plan_needs(keys, step_combos, wanted)
        missing = self._missing_plans(wanted, needs)
        startable = (
            bool(missing)
            and len(wanted) <= self.max_plans
            and max(t.numel() for t in wanted.values()) <= self.max_plan_width
            and not (self._host_tier is not None and self._host_tier.has_all(missing))
        )
        if self._share_group is not None:
            try:
                if startable:
                    self._agree_branch("build", missing, needs)
                else:
                    self._agree_branch("skip")
            except Exception as exc:
                logger.warning("MiniMax H3 AdaLN prefetch not started: %s", exc)
                return False
        if not startable:
            return False
        device = self.plan_lengths.device
        shared = self._share_group is not None
        try:
            assignments, slots, writes, publication = self._prepare_shared(
                shared,
                wanted=wanted,
                missing=missing,
                embed=embed,
                device=device,
                needs=needs,
            )
        except Exception as exc:
            if not shared:
                raise
            # Every rank declines alike; denoising builds (and agrees) again.
            logger.warning("MiniMax H3 AdaLN prefetch not started: %s", exc)
            return False
        try:
            pending = self._start_pending(
                wanted, missing, assignments, slots, writes, shared, publication, device
            )
        except BaseException:
            self._release(assignments, writes)
            if shared:  # its peers' builds wait for this rank's; they time out
                self._stop_sharing("the prefetch could not start")
            raise
        self._pending = pending
        logger.info(
            "MiniMax H3 AdaLN prefetch: building %d plan(s) in the background",
            len(missing),
        )
        return True

    def _start_pending(
        self, wanted, missing, assignments, slots, writes, shared, publication, device
    ) -> _PendingBuild:
        """The background build of start_build's reserved slots, started."""
        after = torch.cuda.Event()
        after.record(torch.cuda.current_stream(device))
        pending = _PendingBuild(
            wanted=wanted,
            missing=missing,
            assignments=assignments,
            slots=slots,
            numerics=_numerics_state(),
            started=time.perf_counter(),
            writes=writes,
            shared=shared,
            publication=publication,
        )

        def run() -> None:
            try:
                if device.index is not None:
                    torch.cuda.set_device(device)
                pending.done, pending.report = self._project_plans_direct(
                    slots,
                    tp_size=1,
                    tp_rank=0,
                    device=device,
                    after=after,
                    shared=shared,
                    writes=writes,
                )
                pending.done.synchronize()
                pending.report["build_s"] = time.perf_counter() - pending.started
            except BaseException as exc:  # surfaced by _finish_pending
                pending.error = exc

        pending.thread = threading.Thread(
            target=run, name="minimax-h3-adaln-prefetch", daemon=True
        )
        pending.thread.start()
        return pending

    def _discard_pending(self) -> None:
        """Join a prefetch left by a failed request and drop it: its plans come from the old weights."""
        pending, self._pending = self._pending, None
        if pending is None:
            return
        pending.thread.join()
        if pending.done is not None:
            pending.done.synchronize()
        self._release(pending.assignments, pending.writes)

    def _finish_pending(self) -> None:
        pending, self._pending = self._pending, None
        if pending is None:
            return
        joined = time.perf_counter()
        pending.thread.join()
        waited = time.perf_counter() - joined
        if pending.error is None and _numerics_state() != pending.numerics:
            pending.error = RuntimeError(
                "GEMM numerics switches changed between request start and denoising"
            )
        publication = pending.publication
        if pending.error is None and publication is None:
            try:
                publication = self._prepare_publication(pending.writes)
            except Exception as exc:  # agreed below for a shared build
                pending.error = exc
        if pending.shared:
            # Commit or drop on every rank alike: a rank that keeps a build its
            # peers dropped would disagree with them on what is missing.
            try:
                self._agree(pending.error, "the prefetched build")
            except RuntimeError as exc:
                pending.error = exc
        if pending.error is not None:
            # Lengths never flipped, so the slots stayed invisible.
            self._release(pending.assignments, pending.writes)
            logger.warning(
                "MiniMax H3 AdaLN prefetch dropped (%s); building at denoise start",
                pending.error,
            )
            return
        torch.cuda.current_stream(self.plan_lengths.device).wait_event(pending.done)
        self._commit(
            wanted=pending.wanted,
            missing=pending.missing,
            assignments=pending.assignments,
            slots=pending.slots,
            writes=pending.writes,
            publication=publication,
        )
        logger.info(
            "MiniMax H3 AdaLN prefetch: %d plan(s) built in %.2f s from request start; "
            "denoising waited %.2f s for it; %s",
            len(pending.missing),
            pending.report.get("build_s", float("nan")),
            waited,
            self._describe_build(pending.report),
        )

    # -- sidecar export ----------------------------------------------------------------------------

    def _export_due(self, exportable: bool) -> bool:
        """Whether this build is an export run's request (its first non-warmup one)."""
        from sglang.multimodal_gen import envs

        return bool(
            envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT
            and exportable
            and not self._exported
            and self.weight_files is not None
        )

    def _maybe_export(
        self, wanted: dict[tuple[int, ...], torch.Tensor], exportable: bool = True
    ) -> None:
        """Offline export run: rank 0 writes this table as a sidecar, then the request ends.

        An "early exit" of the first request, right after its AdaLN build and
        before denoising; it shares the build code with the online fallback
        but is not part of serving. Warmup requests are skipped. Every rank
        raises the same MiniMaxH3AdalnExportFinished, carrying rank 0's outcome.
        """
        from sglang.multimodal_gen import envs

        path = envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT
        if not path or not exportable or self._exported or self.weight_files is None:
            return
        self._exported = True
        distributed = torch.distributed.is_initialized()
        outcome = f"sidecar written to {path}"
        if not distributed or torch.distributed.get_rank() == 0:
            try:
                self._export(path, wanted)
            except Exception as exc:  # other ranks are waiting at the barrier
                outcome = f"export to {path} failed: {exc}"
                logger.error("MiniMax H3 AdaLN %s", outcome)
        # Every rank waits for rank 0's write and reports its actual outcome.
        outcome = _gather_world({"outcome": outcome})[0]["outcome"]
        logger.info(
            "MiniMax H3 AdaLN export run finished; ending the request before denoising"
        )
        raise MiniMaxH3AdalnExportFinished(
            f"MiniMax H3 AdaLN export run: {outcome}; the request ends before denoising "
            "(SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT)"
        )

    def _export(self, path: str, wanted: dict[tuple[int, ...], torch.Tensor]) -> None:
        keys = list(wanted)
        lengths = [wanted[key].numel() for key in keys]
        width = max(lengths)
        device = self.block_params.device
        index = torch.tensor(
            [self._slots[key] for key in keys], dtype=torch.int64, device=device
        )
        block = self.block_params.index_select(0, index)[:, :width].cpu()
        final = self.final_params.index_select(0, index)[:, :width].cpu()
        timesteps = self.plan_timesteps.index_select(0, index)[:, :width].cpu()
        for row, length in enumerate(lengths):
            # Rows past a plan's length are never read; keep them deterministic.
            block[row, length:] = 0
            final[row, length:] = 0
            timesteps[row, length:] = 0
        began = time.perf_counter()
        write_aligned_safetensors(
            path,
            [
                ("block_params", block),
                ("final_params", final),
                ("plan_timesteps", timesteps),
                ("plan_lengths", torch.tensor(lengths, dtype=torch.int64)),
            ],
            {
                "format_version": self._FORMAT_VERSION,
                "model_variant": str(self.model_variant or ""),
                "producer": "sglang MiniMax-H3 online AdaLN build",
                "precision": self.precision,
                "tp_size": str(get_tp_world_size()),
                "source_sha256": self._source_digest
                or _adaln_source_digest(self.weight_files),
                "num_plans": str(len(keys)),
                "plan_width": str(width),
            },
        )
        logger.info(
            "MiniMax H3 AdaLN export: %d plan(s) x %d timestep(s), %.2f GiB, to %s in %.1f s",
            len(keys),
            width,
            (block.numel() + final.numel()) * 2 / 2**30,
            path,
            time.perf_counter() - began,
        )

    def _allocate_slots(
        self,
        *,
        wanted: dict[tuple[int, ...], torch.Tensor],
        missing: dict[tuple[int, ...], torch.Tensor],
    ) -> dict[tuple[int, ...], int]:
        """Reserve one slab slot per missing plan, evicting LRU plans if needed.

        Reserved slots stay invisible (length 0) until the caller commits them
        into ``self._slots``.
        """
        for key in wanted:
            if key in self._slots:
                self._slots.move_to_end(key)
        shortfall = len(missing) - len(self._free_slots)
        if shortfall > 0:
            # The wanted-count check in build() guarantees enough resident
            # plans outside this request to cover the shortfall, in LRU order.
            victims = [key for key in self._slots if key not in wanted][:shortfall]
            for key in victims:
                slot = self._slots.pop(key)
                # Zero the length first: the slot must be invisible to lookup
                # and resolve_slots before its contents are overwritten.
                self.plan_lengths[slot] = 0
                self._on_evict(slot)
                self._free_slots.append(slot)
        return {key: self._free_slots.pop() for key in missing}

    def _swap_in_from_host(
        self,
        *,
        wanted: dict[tuple[int, ...], torch.Tensor],
        missing: dict[tuple[int, ...], torch.Tensor],
    ) -> None:
        """Fill the missing GPU slots from pinned host pages, no weight pass."""
        assert self._host_tier is not None
        device = self.block_params.device
        assignments = self._allocate_slots(wanted=wanted, missing=missing)
        try:
            for key, timesteps in missing.items():
                slot = assignments[key]
                self.plan_timesteps[slot, : timesteps.numel()] = timesteps.to(device)
            self._host_tier.copy_to_gpu(
                assignments,
                block_params=self.block_params,
                final_params=self.final_params,
            )
        except BaseException:
            # Lengths never flipped, so the slots stayed invisible; hand them
            # back or the free-list invariant breaks and a later admission-
            # accepted request pops from an empty list.
            self._free_slots.extend(assignments.values())
            raise
        # The compute stream must observe the H2D copies before any forward
        # reads the slots; lengths flip last so half-filled slots stay hidden.
        self._host_tier.fence_gpu_reads()
        for key, timesteps in missing.items():
            self.plan_lengths[assignments[key]] = timesteps.numel()
        self._slots.update(assignments)
        self.stats.host_hit_plans += len(missing)
        logger.debug(
            "MiniMax H3 AdaLN: %d plan(s) from the host cache, %d/%d resident",
            len(missing),
            len(self._slots),
            self.max_plans,
        )

    def invalidate(self) -> None:
        """Drop every cached plan; call between requests after a weight swap."""
        self._discard_pending()
        self._weight_index = None  # the next direct build indexes the new weight_files
        if self._reader is not None:
            # Open descriptors would keep reading a replaced file's old inode.
            self._reader.stream.synchronize()
            self._reader.close()
        self._step_block_params = None
        if self._host_tier is not None:
            self._host_tier.synchronize()
            self._host_tier.clear()
        self._slots.clear()
        self._free_slots = list(range(self.max_plans))
        self.plan_lengths.zero_()
        for slot in range(self.max_plans):
            self._on_evict(slot)

    def _project_plans_from_checkpoint(
        self,
        slots: list[tuple[int, int, torch.Tensor]],
        *,
        tp_size: int,
        tp_rank: int,
        device: torch.device,
    ) -> None:
        with ExitStack() as stack:
            handles = [
                stack.enter_context(safe_open(f, framework="pt", device=str(device)))
                for f in self.weight_files
            ]
            index = {name: h for h in handles for name in h.keys()}

            def read_shard(name: str, out_features: int) -> torch.Tensor:
                if tp_size == 1:
                    tensor = index[name].get_tensor(name)
                else:
                    shard = out_features // tp_size
                    start = tp_rank * shard
                    tensor = index[name].get_slice(name)[start : start + shard]
                if self.precision == "fp32":
                    tensor = tensor.float()
                return tensor

            def project(adaln_input: torch.Tensor, weight, bias) -> torch.Tensor:
                out = nn.functional.linear(adaln_input, weight, bias)
                return tensor_model_parallel_all_gather(out) if tp_size > 1 else out

            for layer in range(self.num_layers):
                prefix = f"blocks.{layer}.adaln_proj.linear"
                weight = read_shard(f"{prefix}.weight", self.block_width)
                bias = read_shard(f"{prefix}.bias", self.block_width)
                for slot, length, adaln_input in slots:
                    self._store_block(
                        layer,
                        [(slot, length, adaln_input)],
                        project(adaln_input, weight, bias),
                        None,
                    )
                del weight, bias
            prefix = "final_layer.adaln_proj.linear"
            weight = read_shard(f"{prefix}.weight", self.final_width)
            bias = read_shard(f"{prefix}.bias", self.final_width)
            for slot, length, adaln_input in slots:
                self.final_params[slot, :length] = project(adaln_input, weight, bias)
            del weight, bias

    def resolve_slots(
        self,
        step_timesteps: list[torch.Tensor],
        *,
        keys: list[tuple[int, ...]] | None = None,
    ) -> torch.Tensor:
        """Per-step slab slots as one device tensor, resolved on the host.

        Forward receives one scalar view per step. Keeping it a device tensor
        matters twice over: a Python int would enter the breakable-CUDA-graph
        replay signature (one graph per slot value), and an int baked into a
        captured gather would read the wrong slab row after slot reuse.
        """
        if keys is None:
            keys = [_plan_key(timesteps) for timesteps in step_timesteps]
        slots = []
        for key in keys:
            slot = self._slots.get(key)
            if slot is None:
                raise ValueError(_UNCOVERED)
            slots.append(slot)
        return torch.tensor(slots, dtype=torch.int64, device=self.plan_lengths.device)

    def lookup(self, unique_timesteps: torch.Tensor) -> torch.Tensor:
        num_timesteps = unique_timesteps.shape[0]
        if num_timesteps > self.plan_timesteps.shape[1]:
            # Without this the slice below silently clamps and the comparison
            # dies on a shape mismatch instead of the real reason.
            raise ValueError(_UNCOVERED)
        matches = self.plan_lengths.eq(num_timesteps) & self.plan_timesteps[
            :, :num_timesteps
        ].eq(unique_timesteps).all(dim=-1)
        if not bool(matches.any()):
            raise ValueError(_UNCOVERED)
        return matches.to(torch.int64).argmax()

    def begin_step(
        self, *, cache_plan_index: torch.Tensor, num_timesteps: int
    ) -> None:
        # Cache-DiT wraps the stack and forwards identical kwargs to every
        # layer. Publish one gathered slab; each real layer selects its row.
        self._step_block_params = self.block_all(
            cache_plan_index=cache_plan_index, num_timesteps=num_timesteps
        )

    def block_for_current_step(self, index: int) -> tuple[torch.Tensor, ...]:
        if self._step_block_params is None:
            raise ValueError("MiniMax H3 AdaLN cache: begin_step() is required")
        return self._step_block_params[index]

    def block_all(
        self,
        *,
        cache_plan_index: torch.Tensor,
        num_timesteps: int,
    ) -> tuple[tuple[torch.Tensor, ...], ...]:
        """Every block's AdaLN tuple via one layer-major slab gather."""
        stacked = self.block_params.permute(2, 0, 1, 3)[
            :, cache_plan_index, :num_timesteps
        ]
        stacked = stacked.reshape(self.num_layers, -1, 6, self.hidden_size)
        return tuple(tuple(layer.unbind(dim=1)) for layer in stacked)

    def final(
        self,
        cache_plan_index: torch.Tensor,
        num_timesteps: int,
    ) -> tuple[torch.Tensor, ...]:
        params = self.final_params[cache_plan_index, :num_timesteps]
        return tuple(params.reshape(-1, 2, self.hidden_size).unbind(dim=1))


# -- entry layout --------------------------------------------------------------------------------------

_ENTRY_FORMAT_VERSION = "3"
_TYPES = MINIMAX_H3_ADALN_MODALITY_NUM


def adaln_sidecar_format(path: str) -> str | None:
    """format_version of an AdaLN sidecar, read from its header only."""
    _, metadata = read_safetensors_header(path)
    return metadata.get("format_version")


def _all_combos(length: int) -> frozenset[int]:
    """Every (timestep, token type) of a plan as a combined index j * 3 + type."""
    return frozenset(range(length * _TYPES))


class MiniMaxH3AdalnEntryCache(MiniMaxH3AdalnCache):
    """The AdaLN table stored per entry rather than per plan.

    An entry is one (plan, timestep, token type): every layer's six H-wide
    vectors (50 x 6 x 5376 bf16, ~3.1 MiB). The tokens of a request carry
    only some (timestep, token type) pairs -- for t2va 3 of the 6 a
    two-timestep plan could hold: the video timestep for visual and text
    tokens, the audio timestep for audio tokens -- and only those are kept on
    the device. ``plan_entry_rows[slot, timestep, type]`` names each entry's
    row, or a zero row when absent, so begin_step still hands the blocks
    [timesteps x 3] rows addressed by the unchanged combined index. Every pair
    a request's tokens address is made present before denoising.

    The values are the same GEMM outputs the plan slab holds, sliced.
    Sidecar format 3 keeps the full table type-major, one 4 KiB-aligned run
    per entry, so a load reads only the entries in use.
    """

    _FORMAT_VERSION = _ENTRY_FORMAT_VERSION

    def __init__(self, arch: MiniMaxH3DiTArchConfig, **kwargs) -> None:
        super().__init__(arch, **kwargs)
        if self.host_cache_bytes:
            logger.info(
                "MiniMax H3 AdaLN entry layout: host tier disabled (entries live on the device only)"
            )
            self.host_cache_bytes = 0
        self.entry_width = 6 * self.hidden_size
        self._entry_rows: dict[int, dict[tuple[int, int], int]] = {}
        self._free_entries: list[int] = []
        self._dummy_entry = 0
        # The (timestep, type) pairs the last request's tokens use, for export metadata.
        self._request_combos: dict[tuple[int, ...], frozenset[int]] | None = None
        # (extent, plans, width, digests) of a format-3 sidecar, for reads on demand.
        self._sidecar_entries: tuple | None = None

    # -- storage ---------------------------------------------------------------------------------

    def _entry_capacity(self, plans: int, width: int) -> int:
        from sglang.multimodal_gen import envs

        if envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT:
            return plans * width * _TYPES  # an export keeps every type of every plan
        # Each timestep is carried by one token type; the video timestep also by text.
        return plans * (width + 1)

    def _allocate_entries(
        self, device: torch.device, *, plans: int, width: int, capacity: int
    ) -> None:
        """Fixed tables, written in place only (breakable CUDA graph keys on pointers)."""

        def buffer(name: str, tensor: torch.Tensor) -> None:
            self.register_buffer(name, tensor, persistent=False)

        buffer(
            "plan_timesteps",
            torch.zeros((plans, width), dtype=_FP32_DTYPE, device=device),
        )
        buffer("plan_lengths", torch.zeros((plans,), dtype=torch.int64, device=device))
        buffer(
            "final_params",
            torch.zeros(
                (plans, width, self.final_width), dtype=_BF16_DTYPE, device=device
            ),
        )
        buffer(
            "entry_params",
            torch.zeros(
                (capacity + 1, self.num_layers, self.entry_width),
                dtype=_BF16_DTYPE,
                device=device,
            ),
        )
        self._dummy_entry = capacity  # the zero row absent entries point at
        buffer(
            "plan_entry_rows",
            torch.full(
                (plans, width, _TYPES), capacity, dtype=torch.int64, device=device
            ),
        )
        self._entry_rows = {}
        self._free_entries = list(range(capacity - 1, -1, -1))
        entry_mib = self.num_layers * self.entry_width * 2 / 2**20
        logger.info(
            "MiniMax H3 AdaLN entry table: %d entries x %.2f MiB = %.2f GiB "
            "(%d plans x %d timesteps)",
            capacity,
            entry_mib,
            capacity * entry_mib / 1024,
            plans,
            width,
        )

    def _allocate(self, device: torch.device) -> None:
        self._allocate_entries(
            device,
            plans=self.max_plans,
            width=self.max_plan_width,
            capacity=self._entry_capacity(self.max_plans, self.max_plan_width),
        )

    def _load_sidecar(self, device: torch.device) -> None:
        if device.type != "cuda":
            raise ValueError(
                "a format-3 sidecar is read with direct I/O onto a CUDA device, and "
                f"the AdaLN table's device is {device}"
            )
        self._load_entry_sidecar(device)

    def _direct_build(self, device: torch.device) -> bool:
        return device.type == "cuda"  # entries are always built through direct I/O

    def _forget_sidecar(self) -> None:
        super()._forget_sidecar()
        self._entry_rows.clear()
        self._free_entries = []
        self._sidecar_entries = None

    # -- which entries a request needs -----------------------------------------------------------

    def _plan_needs(self, keys, step_combos, wanted):
        from sglang.multimodal_gen import envs

        export = bool(envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_EXPORT)
        needs: dict[tuple[int, ...], set[int]] = {}
        used: dict[tuple[int, ...], set[int]] = {}
        for index, key in enumerate(keys):
            full = _all_combos(wanted[key].numel())
            if step_combos is None:
                combos = full
            else:
                combos = frozenset(c for c in step_combos[index] if c in full)
                used.setdefault(key, set()).update(combos)
            needs.setdefault(key, set()).update(full if export else combos)
        if used:
            self._request_combos = {
                key: frozenset(value) for key, value in used.items()
            }
        return {key: frozenset(value) for key, value in needs.items()}

    def _stored(self, slot: int) -> set[int]:
        return {j * _TYPES + kind for (j, kind) in self._entry_rows.get(slot, {})}

    def _missing_plans(self, wanted, needs):
        missing = {}
        for key, timesteps in wanted.items():
            slot = self._slots.get(key)
            if slot is None or not needs[key] <= self._stored(slot):
                missing[key] = timesteps
        return missing

    def _take_entries(self, slot: int, combos, writes: dict) -> None:
        for combo in sorted(combos):
            if not self._free_entries:
                raise ValueError(
                    "MiniMax H3 AdaLN entry table is full: it holds "
                    f"{self.entry_params.shape[0] - 1} (timestep, token type) entries "
                    "(plans x (plan width + 1)), and this request needs pairs it has no "
                    "room for next to those earlier requests left. The entry layout "
                    "(SGLANG_DIFFUSION_MINIMAX_H3_ADALN_ONLINE=direct-entry) serves a "
                    "fixed recipe: every plan keeps which timestep goes to video and "
                    "which to audio. A request that changes flow_shift or "
                    "audio_flow_shift so that the same timesteps swap modalities needs "
                    "the plan layout (ONLINE=direct), or a sidecar exported with its "
                    "schedule"
                )
            writes.setdefault(slot, []).append(
                (combo // _TYPES, combo % _TYPES, self._free_entries.pop())
            )

    def _prepare_slots(self, *, wanted, missing, embed, device, needs=None):
        new = {key: value for key, value in missing.items() if key not in self._slots}
        assignments = self._allocate_slots(wanted=wanted, missing=new)
        writes: dict[int, list[tuple[int, int, int]]] = {}
        slots = []
        try:
            for key, timesteps in missing.items():
                slot = assignments[key] if key in assignments else self._slots[key]
                stored = set() if key in assignments else self._stored(slot)
                self._take_entries(slot, needs[key] - stored, writes)
                adaln_input = embed(timesteps.to(device))
                if self.precision == "fp32":
                    adaln_input = adaln_input.float()
                slots.append((slot, timesteps.numel(), adaln_input))
                self.plan_timesteps[slot, : timesteps.numel()] = timesteps.to(device)
        except BaseException:
            self._release(assignments, writes)
            raise
        return assignments, slots, writes

    def _release(self, assignments, writes) -> None:
        super()._release(assignments, writes)
        for entries in (writes or {}).values():
            self._free_entries.extend(row for _, _, row in entries)

    def _on_evict(self, slot: int) -> None:
        rows = self._entry_rows.pop(slot, None)
        if rows:
            self._free_entries.extend(rows.values())
        if "plan_entry_rows" in self._buffers:
            self.plan_entry_rows[slot].fill_(self._dummy_entry)

    def _prepare_publication(self, writes):
        """The index tensors that point the plans at new entries, allocated before any is published."""
        flat = [
            (slot, j, kind, row)
            for slot, entries in (writes or {}).items()
            for j, kind, row in entries
        ]
        if not flat:
            return None
        device = self.plan_entry_rows.device
        columns = tuple(
            torch.tensor(column, dtype=torch.int64, device=device)
            for column in zip(*flat)
        )
        return flat, columns

    def _publish(self, publication) -> None:
        """Point the plans at their new entries (after the entries are written)."""
        if publication is None:
            return
        flat, (slot_t, j_t, kind_t, row_t) = publication
        self.plan_entry_rows[slot_t, j_t, kind_t] = row_t
        for slot, j, kind, row in flat:
            self._entry_rows.setdefault(slot, {})[(j, kind)] = row

    # -- projection output -> entries ------------------------------------------------------------

    def _job_maps(self, jobs, writes, device):
        maps = []
        for job in jobs:
            src: list[int] = []
            dst: list[int] = []
            row = 0
            for slot, length, _ in job:
                for j, kind, entry in (writes or {}).get(slot, ()):
                    src.append((row + j) * _TYPES + kind)
                    dst.append(entry)
                row += length
            maps.append(
                (
                    torch.tensor(src, dtype=torch.int64, device=device),
                    torch.tensor(dst, dtype=torch.int64, device=device),
                )
                if dst
                else None
            )
        return maps

    def _store_block(self, layer: int, job, out: torch.Tensor, job_map) -> None:
        if job_map is None:
            return
        src, dst = job_map
        # out is [rows, 3 x 6H]: row r's type k is flat row r * 3 + k. Indexed
        # writes do not cast, so round to the table dtype as a slice copy would.
        rows = out.reshape(-1, self.entry_width).index_select(0, src)
        self.entry_params[dst, layer] = rows.to(self.entry_params.dtype)

    def _exchange_views(self, slots, device, writes):
        """As the plan slab's exchange, but each layer moves only the new entries' rows."""
        # In the request's plan order, then (timestep, token type): the same on
        # every rank, whatever physical rows each one's free list handed out.
        rows = [
            row
            for slot, _, _ in slots
            for _, _, row in sorted((writes or {}).get(slot, ()))
        ]
        rows_index = torch.tensor(rows, dtype=torch.int64, device=device)
        final_index = torch.tensor(
            [slot for slot, _, _ in slots], dtype=torch.int64, device=device
        )
        width = max(length for _, length, _ in slots)

        def spec(layer):
            if layer is None:
                return (len(slots), width, self.final_width), self.final_params.dtype
            return (len(rows), self.entry_width), self.entry_params.dtype

        def read(layer, out):
            shape, dtype = spec(layer)
            if layer is None:
                table, index = self.final_params[:, :width], final_index
            else:
                table, index = self.entry_params[:, layer], rows_index
            torch.index_select(table, 0, index, out=out.view(dtype).view(shape))

        def write(layer, data):
            if layer is None:
                self.final_params[final_index, :width] = data
            else:
                self.entry_params[rows_index, layer] = data

        return spec, read, write, f", {len(rows)} entries"

    # -- lookup ----------------------------------------------------------------------------------

    def block_all(
        self,
        *,
        cache_plan_index: torch.Tensor,
        num_timesteps: int,
    ) -> tuple[tuple[torch.Tensor, ...], ...]:
        """Every block's AdaLN tuple: the plan's entries gathered layer-major.

        Rows follow the combined index j * 3 + type exactly as in the plan
        slab; pairs the request does not use read the zero row.
        """
        rows = self.plan_entry_rows[cache_plan_index, :num_timesteps].reshape(-1)
        gathered = self.entry_params.index_select(0, rows)
        stacked = gathered.transpose(0, 1).reshape(
            self.num_layers, -1, 6, self.hidden_size
        )
        return tuple(tuple(layer.unbind(dim=1)) for layer in stacked)

    # -- format-3 sidecar ------------------------------------------------------------------------

    def _entry_extent(self, index: int) -> TensorExtent:
        """Entry `index` ((type x plans + plan) x width + timestep) of the format-3 sidecar."""
        entry = self._sidecar_entries[0]
        row_bytes = self.num_layers * self.entry_width * 2
        return TensorExtent(
            entry.path,
            _BF16_DTYPE,
            (row_bytes // 2,),
            entry.offset + index * entry.shape[3] * 2,
            row_bytes,
        )

    def _read_entries(self, reader: StagedDirectReader, writes: dict) -> None:
        _, plans, width, digests = self._sidecar_entries
        for slot, entries in writes.items():
            for j, kind, row in entries:
                index = (kind * plans + slot) * width + j
                expected = digests[index] if digests else None
                digest = hashlib.sha256() if expected else None
                reader.read_into(
                    self._entry_extent(index),
                    self.entry_params[row].reshape(-1).view(torch.uint8),
                    digest=digest,
                )
                if digest is not None and digest.hexdigest() != expected:
                    raise _SidecarIntegrityError(
                        f"MiniMax H3 AdaLN cache entry (type {kind}, plan {slot}, "
                        f"timestep {j}) fails its sha256"
                    )

    def _entry_metadata(
        self,
        metadata: dict[str, str],
        plan_lengths: torch.Tensor,
        width: int,
        verify: bool,
    ) -> tuple[list[list[int]] | None, list[str] | None]:
        """used_combos and entry_sha256 of a format-3 sidecar, checked against its tensors.

        Either one comes from the exporting run's metadata; a list of the wrong
        length or with out-of-range entries means a truncated, edited or
        foreign file, which must not be indexed (and is not served).
        """
        plans = int(plan_lengths.shape[0])

        def parse(name: str):
            try:
                return json.loads(metadata[name])
            except ValueError as exc:
                raise ValueError(f"metadata {name} is not valid JSON ({exc})") from exc

        used = None
        if "used_combos" in metadata:
            used = parse("used_combos")
            if not isinstance(used, list) or len(used) != plans:
                found = (
                    f"{len(used)} lists"
                    if isinstance(used, list)
                    else type(used).__name__
                )
                raise ValueError(
                    f"metadata used_combos should hold one list per plan ({plans}), "
                    f"found {found}"
                )
            for p, combos in enumerate(used):
                limit = int(plan_lengths[p]) * _TYPES
                if not isinstance(combos, list) or not all(
                    isinstance(c, int) and 0 <= c < limit for c in combos
                ):
                    raise ValueError(
                        f"metadata used_combos[{p}] should list (timestep x 3 + token "
                        f"type) indices below {limit}, found {str(combos)[:80]}"
                    )
        digests = None
        if verify and "entry_sha256" not in metadata:
            raise ValueError(
                "metadata entry_sha256 is missing: format-3 sidecars record a sha256 "
                "per entry, so this one cannot be verified (re-export it, or set "
                "SGLANG_DIFFUSION_MINIMAX_H3_ADALN_VERIFY=0 to serve it unchecked)"
            )
        if verify:
            digests = parse("entry_sha256")
            count = _TYPES * plans * width
            if (
                not isinstance(digests, list)
                or len(digests) != count
                or not all(isinstance(d, str) and len(d) == 64 for d in digests)
            ):
                found = (
                    f"{len(digests)} items"
                    if isinstance(digests, list)
                    else type(digests).__name__
                )
                raise ValueError(
                    f"metadata entry_sha256 should hold {count} sha256 hex digests "
                    f"(3 token types x {plans} plans x width {width}), found {found}"
                )
        return used, digests

    def _load_entry_sidecar(self, device: torch.device) -> None:
        from sglang.multimodal_gen import envs

        if not os.path.isfile(self.path):
            raise ValueError(f"MiniMax H3 AdaLN cache does not exist: {self.path}")
        extents, metadata = read_safetensors_header(self.path)
        self._check_sidecar_metadata(metadata)
        for name in ("entry_params", "final_params", "plan_timesteps", "plan_lengths"):
            if name not in extents:
                raise ValueError(f"MiniMax H3 AdaLN cache lacks {name}")
        plan_timesteps = read_small_tensor(extents["plan_timesteps"])
        plan_lengths = read_small_tensor(extents["plan_lengths"])
        if (
            plan_timesteps.dtype != _FP32_DTYPE
            or plan_timesteps.ndim != 2
            or plan_lengths.dtype != torch.int64
            or plan_lengths.shape != (plan_timesteps.shape[0],)
            or (plan_lengths < 1).any()
            or (plan_lengths > plan_timesteps.shape[1]).any()
        ):
            raise ValueError("MiniMax H3 AdaLN cache has invalid timestep plans")
        plans, width = plan_timesteps.shape
        entry = extents["entry_params"]
        if (
            entry.dtype != _BF16_DTYPE
            or len(entry.shape) != 4
            or entry.shape[:3] != (_TYPES, plans, width)
            or entry.shape[3] < self.num_layers * self.entry_width
        ):
            raise ValueError("MiniMax H3 AdaLN cache has invalid entry_params")
        final = extents["final_params"]
        if final.dtype != _BF16_DTYPE or final.shape != (
            plans,
            width,
            self.final_width,
        ):
            raise ValueError("MiniMax H3 AdaLN cache has invalid final_params")
        verify = envs.SGLANG_DIFFUSION_MINIMAX_H3_ADALN_VERIFY
        if verify:
            self._verify_sidecar_tensor(metadata, "plan_timesteps", plan_timesteps)
            self._verify_sidecar_tensor(metadata, "plan_lengths", plan_lengths)
        used, digests = self._entry_metadata(metadata, plan_lengths, width, verify)
        needed = {
            p: frozenset(used[p]) if used else _all_combos(int(plan_lengths[p]))
            for p in range(plans)
        }
        self.max_plans, self.max_plan_width = plans, width
        capacity = max(plans * (width + 1), sum(len(v) for v in needed.values()))
        self._allocate_entries(device, plans=plans, width=width, capacity=capacity)
        self.plan_timesteps.copy_(plan_timesteps.to(device))
        self.plan_lengths.copy_(plan_lengths.to(device))
        self._free_slots = []  # a sidecar's plans never move
        for p in range(plans):
            self._slots[_plan_key(plan_timesteps[p, : int(plan_lengths[p])])] = p
        self._sidecar_entries = (entry, plans, width, digests)
        writes: dict[int, list[tuple[int, int, int]]] = {}
        for p in range(plans):
            self._take_entries(p, needed[p], writes)
        scratch = (
            torch.empty(
                self.num_layers * self.entry_width * 2, dtype=torch.uint8, device=device
            )
            if digests
            else None
        )
        reader = StagedDirectReader(chunk_bytes=self._staging_bytes(), device=device)
        # The copy stream writes the tables the current stream just zeroed.
        reader.stream.wait_stream(torch.cuda.current_stream(device))
        unread = 0
        try:
            expected = metadata.get("sha256.final_params") if verify else None
            digest = hashlib.sha256() if expected else None
            reader.read_into(
                final, self.final_params.reshape(-1).view(torch.uint8), digest=digest
            )
            if digest is not None and digest.hexdigest() != expected:
                raise _SidecarIntegrityError(
                    "MiniMax H3 AdaLN cache final_params fails its sha256"
                )
            self._read_entries(reader, writes)
            if digests:
                # The entries left out are checked now too: one read on demand
                # later must not fail on a single rank in the middle of a request.
                unread = self._verify_unread_entries(
                    reader, needed, plan_lengths, scratch
                )
            torch.cuda.current_stream(device).wait_event(reader.record())
            logger.info(
                "MiniMax H3 AdaLN sidecar %s (format 3): %d of %d entries; %s through "
                "%.0f MiB pinned staging; sha256 %s",
                self.path,
                sum(len(v) for v in writes.values()),
                int(plan_lengths.sum()) * _TYPES,
                reader.stats.describe(),
                reader.pinned_bytes / 2**20,
                f"checked for every entry ({unread} read only to check)"
                if digests
                else "not recorded",
            )
        finally:
            reader.release()
        self._publish(self._prepare_publication(writes))

    def _verify_unread_entries(self, reader, needed, plan_lengths, scratch) -> int:
        """Check every entry the load did not keep against its sha256; returns how many."""
        _, plans, width, digests = self._sidecar_entries
        count = 0
        for kind in range(_TYPES):
            for p in range(plans):
                for j in range(int(plan_lengths[p])):
                    if j * _TYPES + kind in needed[p]:
                        continue
                    index = (kind * plans + p) * width + j
                    digest = hashlib.sha256()
                    reader.read_into(self._entry_extent(index), scratch, digest=digest)
                    if digest.hexdigest() != digests[index]:
                        raise _SidecarIntegrityError(
                            f"MiniMax H3 AdaLN cache entry (type {kind}, plan {p}, "
                            f"timestep {j}) fails its sha256"
                        )
                    count += 1
        return count

    def ensure_entries(
        self,
        step_timesteps: list[torch.Tensor],
        *,
        step_combos: list[frozenset[int]] | None = None,
        keys: list[tuple[int, ...]] | None = None,
    ) -> None:
        """Read any entry a request needs that the sidecar load left out."""
        if self._sidecar_entries is None:
            return
        if keys is None:
            keys = [_plan_key(timesteps) for timesteps in step_timesteps]
        wanted: OrderedDict[tuple[int, ...], torch.Tensor] = OrderedDict()
        for key, timesteps in zip(keys, step_timesteps):
            wanted.setdefault(key, timesteps)
        needs = self._plan_needs(keys, step_combos, wanted)
        # Reject an uncovered plan before reserving anything for the others.
        if any(key not in self._slots for key in wanted):
            raise ValueError(_UNCOVERED)
        writes: dict[int, list[tuple[int, int, int]]] = {}
        try:
            for key in wanted:
                slot = self._slots[key]
                self._take_entries(slot, needs[key] - self._stored(slot), writes)
        except BaseException:
            self._release({}, writes)
            raise
        if not writes:
            return
        device = self.plan_lengths.device
        reader = None
        try:
            publication = self._prepare_publication(writes)
            reader = StagedDirectReader(
                chunk_bytes=self._staging_bytes(), device=device
            )
            reader.stream.wait_stream(torch.cuda.current_stream(device))
            self._read_entries(reader, writes)
            torch.cuda.current_stream(device).wait_event(reader.record())
        except BaseException:
            if reader is not None:
                _drain(reader.stream)  # no read lands in a row handed back below
            self._release({}, writes)
            raise
        finally:
            if reader is not None:
                reader.release()
        self._publish(publication)
        logger.warning(
            "MiniMax H3 AdaLN: read %d more entries from %s on the request path "
            "(the sidecar's recorded pairs did not cover this request)",
            sum(len(v) for v in writes.values()),
            self.path,
        )

    def _export(self, path: str, wanted: dict[tuple[int, ...], torch.Tensor]) -> None:
        keys = list(wanted)
        lengths = [wanted[key].numel() for key in keys]
        width = max(lengths)
        plans = len(keys)
        row_elements = self.num_layers * self.entry_width
        stride = (
            -(-row_elements * 2 // 4096) * 4096 // 2
        )  # each entry run 4 KiB aligned
        device = self.plan_lengths.device
        order: list[int] = []
        for kind in range(_TYPES):
            for p, key in enumerate(keys):
                mapping = self._entry_rows.get(self._slots[key], {})
                for j in range(width):
                    if j >= lengths[p]:
                        order.append(self._dummy_entry)
                        continue
                    row = mapping.get((j, kind))
                    if row is None:
                        raise ValueError(
                            "MiniMax H3 AdaLN export needs every token type of every plan"
                        )
                    order.append(row)
        rows = self.entry_params.index_select(
            0, torch.tensor(order, dtype=torch.int64, device=device)
        ).cpu()
        entries = torch.zeros((_TYPES, plans, width, stride), dtype=_BF16_DTYPE)
        entries.view(-1, stride)[:, :row_elements] = rows.reshape(-1, row_elements)
        digests = [
            hashlib.sha256(
                memoryview(rows[i].reshape(-1).view(torch.uint8).numpy())
            ).hexdigest()
            for i in range(len(order))
        ]
        slot_index = torch.tensor(
            [self._slots[key] for key in keys], dtype=torch.int64, device=device
        )
        final = self.final_params.index_select(0, slot_index)[:, :width].cpu()
        timesteps = self.plan_timesteps.index_select(0, slot_index)[:, :width].cpu()
        for p, length in enumerate(lengths):
            final[p, length:] = 0
            timesteps[p, length:] = 0
        combos = self._request_combos or {}
        used = [
            sorted(combos.get(key, _all_combos(lengths[p])))
            for p, key in enumerate(keys)
        ]
        began = time.perf_counter()
        write_aligned_safetensors(
            path,
            [
                ("entry_params", entries),
                ("final_params", final),
                ("plan_timesteps", timesteps),
                ("plan_lengths", torch.tensor(lengths, dtype=torch.int64)),
            ],
            {
                "format_version": _ENTRY_FORMAT_VERSION,
                "model_variant": str(self.model_variant or ""),
                "producer": "sglang MiniMax-H3 online AdaLN build (entry layout)",
                "precision": self.precision,
                "tp_size": str(get_tp_world_size()),
                "source_sha256": self._source_digest
                or _adaln_source_digest(self.weight_files),
                "num_plans": str(plans),
                "plan_width": str(width),
                "entry_row_elements": str(row_elements),
                "used_combos": json.dumps(used),
                "entry_sha256": json.dumps(digests),
            },
        )
        logger.info(
            "MiniMax H3 AdaLN export (format 3): %d plan(s) x %d timestep(s) x %d types, "
            "%.2f GiB, to %s in %.1f s",
            plans,
            width,
            _TYPES,
            entries.numel() * 2 / 2**30,
            path,
            time.perf_counter() - began,
        )
