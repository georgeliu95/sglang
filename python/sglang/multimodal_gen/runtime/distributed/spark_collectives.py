# SPDX-License-Identifier: Apache-2.0
"""Device collectives without NCCL for the GB10 delivery (SGLANG_H3_NCCL_FREE).

The process groups are Gloo there; the device collectives H3 still runs are an
AllGather along dim 0 (SP logits, VAE decode tiles). They go over spark_rdma
(ulysses_head_pipeline.spark_rdma.SparkCommunicator: Spark's registered-host RDMA
pipeline), set up on the group's Gloo CPU group.

A SparkCommunicator moves a fixed element count and keeps one progress thread
per peer for the life of the process, so the gathers over one set of ranks share
few communicators. A slice communicator moves bytes (uint8) in fixed 8 MiB slices
per rank, the last slice zero-padded, each slice scattered into the output; its
registered host staging is bounded by the slice size whatever the tensor. A
gather of at most 64 MiB per rank instead gets a communicator of its exact size,
for at most two such sizes per rank set, and gathers straight into the output:
the SP logits of every forward (padding a few MiB up to a slice would multiply
the bytes on the wire), and on 8 ranks the VAE decode tiles (42 MiB per rank at
768p: one pipelined collective instead of serial slices with staging copies; it
registers about 2 x (world - 1) x per_rank bytes of pinned host memory). The SP
and VAE decode groups, which hold the same ranks, share these communicators.
Each is created on first use (the slice communicator by the startup preflight),
on every rank in the same order, with ports from SGLANG_H3_SPARK_COLLECTIVES_PORT
on, and lives as long as the process.

The gathers run once or a few times per forward, so their progress threads back
off when idle instead of polling every 10 us (on GB10 the idle wakeups of one
thread per peer cost GPU clock: CPU and GPU share the power budget), and every
gather wakes them when the GPU reaches it. Arrivals are signal words the peer's
NIC writes (spark_rdma, COLLECTIVES_VERSION >= 3).

The gathers are stream-ordered and never block the host (SparkCommunicator.wait
synchronizes the device, which would cost the step loop its CPU run-ahead):
check_transport() raises any transport error, once per request where the host
synchronizes anyway (end of the video decode).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import torch

from sglang.multimodal_gen import envs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
        GroupCoordinator,
    )

_MIB = 1 << 20
_SUPPORTED_WORLDS = (2, 4, 8)
# 3: signal-word arrivals and SparkCommunicator(idle_backoff_us=); 4: host buffers from the host pool, host_bytes()
_MIN_COLLECTIVES_VERSION = 4
# Bytes per rank of one slice of the slice communicator.
_SLICE_BYTES = 8 * _MIB
# Gathers of at most this many bytes per rank get a communicator of their exact size
# (no padding, no staging copy); at most _MAX_EXACT_SIZES such sizes per rank set.
_EXACT_MAX_BYTES = 64 * _MIB
_MAX_EXACT_SIZES = 2
# Idle backoff of the gather communicators' progress threads: after _IDLE_HOT_US
# without an exchange the poll interval grows up to _IDLE_MAX_US. The hot window
# keeps back-to-back exchanges (a sliced gather) on the 10 us poll.
_IDLE_MAX_US = 100_000
_IDLE_HOT_US = 50_000
# A gather above _LARGE_GATHER_BYTES per rank (the VAE tiles) runs its pairwise
# exchanges one after another; a link that waits past the hot window for its turn
# (behind a late peer) would back off and notice its turn up to _IDLE_MAX_US late,
# once per later link. Its communicator keeps polling for a whole gather.
_LARGE_GATHER_BYTES = 16 * _MIB
_LARGE_GATHER_HOT_US = 1_000_000
_lock = threading.Lock()
_next_port: list[int] = []
_gatherers: dict[tuple[int, ...], "_RankSetGather"] = {}


def nccl_free() -> bool:
    return bool(envs.SGLANG_H3_NCCL_FREE)


def _take_ports(world: int) -> int:
    if not _next_port:
        _next_port.append(int(envs.SGLANG_H3_SPARK_COLLECTIVES_PORT))
    port = _next_port[0]
    _next_port[0] += 2 * (world - 1) + 2
    return port


def _communicator_class():
    try:
        from ulysses_head_pipeline import spark_rdma
    except ImportError as exc:
        raise RuntimeError(
            "SGLANG_H3_NCCL_FREE needs ulysses_head_pipeline.spark_rdma on the "
            "import path"
        ) from exc
    version = getattr(spark_rdma, "COLLECTIVES_VERSION", 0)
    if version < _MIN_COLLECTIVES_VERSION:
        raise RuntimeError(
            f"SGLANG_H3_NCCL_FREE needs spark_rdma COLLECTIVES_VERSION >= "
            f"{_MIN_COLLECTIVES_VERSION}, found {version}"
        )
    return spark_rdma.SparkCommunicator


class _RankSetGather:
    """The gathers over one set of ranks: one uint8 slice communicator for any size,
    plus a communicator of the exact size for each of the few small per-rank sizes
    (the SP logits of every forward), which gathers straight into the output."""

    def __init__(self, coordinator: "GroupCoordinator") -> None:
        if coordinator.world_size not in _SUPPORTED_WORLDS:
            raise RuntimeError(
                f"SGLANG_H3_NCCL_FREE: spark_rdma serves 2, 4 or 8 ranks; group "
                f"{coordinator.unique_name} has {coordinator.world_size}"
            )
        self.world = coordinator.world_size
        self.slice = _SLICE_BYTES
        device = coordinator.device
        index = (
            device.index
            if isinstance(device, torch.device) and device.index is not None
            else torch.cuda.current_device()
        )
        self.group = coordinator.cpu_group
        self.index = index
        self.comm = self._open(self.slice)
        self.exact: dict[int, object] = {}
        self.stage = torch.empty(
            self.world * self.slice, dtype=torch.uint8, device=f"cuda:{index}"
        )
        self.pad = torch.empty(self.slice, dtype=torch.uint8, device=f"cuda:{index}")

    def _open(self, per_rank: int):
        hot = _LARGE_GATHER_HOT_US if per_rank > _LARGE_GATHER_BYTES else _IDLE_HOT_US
        return _communicator_class()(
            self.group,
            self.world * per_rank,
            torch.uint8,
            port=_take_ports(self.world),
            device=self.index,
            idle_backoff_us=(_IDLE_MAX_US, hot),
        )

    def _exact_comm(self, per_rank: int):
        # Every rank gathers the same sizes in the same order, so every rank opens
        # the same communicators in the same order.
        comm = self.exact.get(per_rank)
        if comm is None and len(self.exact) < _MAX_EXACT_SIZES:
            comm = self.exact[per_rank] = self._open(per_rank)
        return comm

    def all_gather(
        self, tensor: torch.Tensor, *, exact: bool = True, host_gate: bool = False
    ) -> torch.Tensor:
        """[n, ...] on every rank -> [world * n, ...], rank order (torch.cat along dim 0).

        exact=False keeps small gathers on the slice communicator (startup probe).
        host_gate: see spark_all_gather."""
        source = tensor.contiguous()
        out = torch.empty(
            (self.world * source.shape[0], *source.shape[1:]),
            dtype=source.dtype,
            device=source.device,
        )
        if source.numel() == 0:
            return out
        if host_gate:
            torch.cuda.current_stream(source.device).synchronize()
        flat_in = source.view(-1).view(torch.uint8)
        per_rank = flat_in.numel()
        if exact and per_rank <= _EXACT_MAX_BYTES and per_rank % self.slice:
            comm = self._exact_comm(per_rank)
            if comm is not None:
                comm.all_gather(flat_in, out.view(-1).view(torch.uint8))
                return out
        flat_out = out.view(-1).view(torch.uint8).view(self.world, per_rank)
        stage = self.stage.view(self.world, self.slice)
        for start in range(0, per_rank, self.slice):
            length = min(self.slice, per_rank - start)
            if length == self.slice:
                piece = flat_in[start : start + length]
            else:
                self.pad[:length].copy_(flat_in[start : start + length])
                self.pad[length:].zero_()
                piece = self.pad
            self.comm.all_gather(piece, self.stage)
            flat_out[:, start : start + length].copy_(stage[:, :length])
        return out

    def check(self) -> None:
        self.comm.wait()
        for comm in self.exact.values():
            comm.wait()


def _gatherer(coordinator: "GroupCoordinator") -> _RankSetGather:
    key = tuple(coordinator.ranks)
    with _lock:
        gather = _gatherers.get(key)
        if gather is None:
            gather = _RankSetGather(coordinator)
            _gatherers[key] = gather
        return gather


def small_all_gather_communicator(coordinator: "GroupCoordinator", per_rank: int):
    """A float32 SparkCommunicator that gathers `per_rank` values from every rank of the
    coordinator's group, for host-visible control values (the MiniMax-H3 Cache-DiT
    decision, cache/h3_cache_early_decision.py). The caller keeps it and must create it
    on every rank in the same order."""
    if coordinator.world_size not in _SUPPORTED_WORLDS:
        raise RuntimeError(
            f"SGLANG_H3_NCCL_FREE: spark_rdma serves 2, 4 or 8 ranks; group "
            f"{coordinator.unique_name} has {coordinator.world_size}"
        )
    device = coordinator.device
    index = (
        device.index
        if isinstance(device, torch.device) and device.index is not None
        else torch.cuda.current_device()
    )
    with _lock:
        port = _take_ports(coordinator.world_size)
    return _communicator_class()(
        coordinator.cpu_group,
        coordinator.world_size * per_rank,
        torch.float32,
        port=port,
        device=index,
        idle_backoff_us=(_IDLE_MAX_US, _IDLE_HOT_US),
    )


def spark_all_gather(
    coordinator: "GroupCoordinator", tensor: torch.Tensor, *, host_gate: bool = False
) -> torch.Tensor:
    """AllGather along dim 0 over spark_rdma (SGLANG_H3_NCCL_FREE).

    host_gate=True: first wait on the host until the calling stream reaches the gather.
    spark_rdma enqueues each received chunk as an arrival wait plus an H2D copy on an
    upload stream. Enqueued ahead of the GPU, such a wait sits in a CUDA hardware queue
    that other streams share (CUDA_DEVICE_MAX_CONNECTIONS), and copies those streams
    enqueue later in the same queue wait behind it until the peers' data arrives (the
    video encoder's frame copies wait for the next VAE gather). The gate costs the
    host its lead over the GPU at this call."""
    if coordinator.world_size == 1:
        return tensor
    if not tensor.is_cuda:
        raise ValueError("spark_all_gather takes CUDA tensors")
    return _gatherer(coordinator).all_gather(tensor, host_gate=host_gate)


def pinned_need(
    gathers: "Sequence[tuple[GroupCoordinator, Sequence[int | None]]]",
) -> int:
    """Host-pool bytes the given gathers will newly take on this rank, in call order: per
    rank set, its slice communicator if it is not open yet, then a communicator of the
    exact size for each per-rank byte size that gets one (_RankSetGather._exact_comm).
    None is a size not known yet, counted at the largest exact communicator
    (_EXACT_MAX_BYTES per rank); a known size that will not get one adds nothing.
    spark_rdma.host_pool.ensure(pinned_need(...)) before the work then places that memory
    ahead of it, instead of in the middle of it."""
    from ulysses_head_pipeline.spark_rdma import host_bytes

    need = 0
    planned: dict[tuple[int, ...], list] = {}
    with _lock:
        for coordinator, sizes in gathers:
            if coordinator.world_size == 1:
                continue
            key = tuple(coordinator.ranks)
            world = coordinator.world_size
            if key not in planned:
                gather = _gatherers.get(key)
                planned[key] = list(gather.exact) if gather is not None else []
                if gather is None:
                    need += host_bytes(world, world * _SLICE_BYTES, torch.uint8)
            exact = planned[key]
            for size in sizes:
                if len(exact) >= _MAX_EXACT_SIZES:
                    break
                if size is None:
                    exact.append(None)
                    need += host_bytes(world, world * _EXACT_MAX_BYTES, torch.uint8)
                elif 0 < size <= _EXACT_MAX_BYTES and size % _SLICE_BYTES and size not in exact:
                    exact.append(size)
                    need += host_bytes(world, world * size, torch.uint8)
    return need


def check_transport() -> None:
    """Raise any spark_rdma transport error of the gathers so far (synchronizes)."""
    with _lock:
        gatherers = list(_gatherers.values())
    for gather in gatherers:
        gather.check()


def check_environment() -> None:
    """SGLANG_H3_NCCL_FREE needs the attention exchange (with its Sage statistics) on
    spark_rdma too, i.e. the GB10 delivery's Spark RDMA head-group path; otherwise it
    would run as device collectives on Gloo groups."""
    import os

    if os.environ.get("SGLANG_H3_GB10_DELIVERY") != "1":
        raise RuntimeError("SGLANG_H3_NCCL_FREE requires SGLANG_H3_GB10_DELIVERY=1")


def preflight(coordinator: "GroupCoordinator") -> None:
    """Connect the group's spark_rdma communicator and check one AllGather.

    Every rank of the group calls this at startup; any rank's failure raises on
    every rank (the setup exchanges errors over Gloo), so the server stops
    instead of serving without its transport.
    """
    if coordinator.world_size == 1:
        return
    probe = torch.full(
        (64,), float(coordinator.rank_in_group), device=coordinator.device
    )
    from ulysses_head_pipeline.spark_rdma import host_pool

    # Place the group's communicator memory now, at startup, before the models load.
    host_pool.ensure(
        pinned_need([(coordinator, ())]),
        f"spark_rdma gathers of {coordinator.unique_name}",
    )
    gather = _gatherer(coordinator)
    gathered = gather.all_gather(probe, exact=False)
    gather.check()
    expected = torch.arange(
        coordinator.world_size, device=coordinator.device, dtype=probe.dtype
    ).repeat_interleave(64)
    if not torch.equal(gathered, expected):
        raise RuntimeError(
            f"SGLANG_H3_NCCL_FREE: spark_rdma AllGather check failed on group "
            f"{coordinator.unique_name}"
        )
