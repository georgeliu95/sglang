# SPDX-License-Identifier: Apache-2.0
"""Device collectives without NCCL for the GB10 delivery (SGLANG_H3_NCCL_FREE).

The process groups are Gloo there; the device collectives H3 still runs are an
AllGather along dim 0 (SP logits, VAE decode tiles). They go over spark_rdma
(ulysses_head_pipeline.spark_rdma.SparkCommunicator: Spark's registered-host RDMA
pipeline), set up on the group's Gloo CPU group.

Every SparkCommunicator keeps one progress thread per peer for the life of the
process, and idle progress threads still wake every few microseconds (CPU load
that slows GPU kernels on GB10). So all gathers over one set of ranks share a
single communicator: it moves bytes (uint8) in fixed slices of
SGLANG_H3_SPARK_GATHER_SLICE_MIB per rank, the last slice zero-padded, and each
slice is scattered into the output. Its registered host staging is bounded by
the slice size whatever the tensor; the SP and VAE decode groups, which hold the
same ranks, use the same communicator. It is created on first use (the startup
preflight), on every rank in the same order, with ports from
SGLANG_H3_SPARK_COLLECTIVES_PORT on, and lives as long as the process.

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
    from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
        GroupCoordinator,
    )

_MIB = 1 << 20
_SUPPORTED_WORLDS = (2, 4, 8)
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
        from ulysses_head_pipeline.spark_rdma import SparkCommunicator
    except ImportError as exc:
        raise RuntimeError(
            "SGLANG_H3_NCCL_FREE needs ulysses_head_pipeline.spark_rdma on the "
            "import path"
        ) from exc
    return SparkCommunicator


class _RankSetGather:
    """One uint8 slice communicator for every gather over one set of ranks."""

    def __init__(self, coordinator: "GroupCoordinator") -> None:
        if coordinator.world_size not in _SUPPORTED_WORLDS:
            raise RuntimeError(
                f"SGLANG_H3_NCCL_FREE: spark_rdma serves 2, 4 or 8 ranks; group "
                f"{coordinator.unique_name} has {coordinator.world_size}"
            )
        self.world = coordinator.world_size
        self.slice = int(envs.SGLANG_H3_SPARK_GATHER_SLICE_MIB) * _MIB
        device = coordinator.device
        index = (
            device.index
            if isinstance(device, torch.device) and device.index is not None
            else torch.cuda.current_device()
        )
        self.comm = _communicator_class()(
            coordinator.cpu_group,
            self.world * self.slice,
            torch.uint8,
            port=_take_ports(self.world),
            device=index,
        )
        self.stage = torch.empty(
            self.world * self.slice, dtype=torch.uint8, device=f"cuda:{index}"
        )
        self.pad = torch.empty(self.slice, dtype=torch.uint8, device=f"cuda:{index}")

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """[n, ...] on every rank -> [world * n, ...], rank order (torch.cat along dim 0)."""
        source = tensor.contiguous()
        out = torch.empty(
            (self.world * source.shape[0], *source.shape[1:]),
            dtype=source.dtype,
            device=source.device,
        )
        if source.numel() == 0:
            return out
        flat_in = source.view(-1).view(torch.uint8)
        per_rank = flat_in.numel()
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


def _gatherer(coordinator: "GroupCoordinator") -> _RankSetGather:
    key = tuple(coordinator.ranks)
    with _lock:
        gather = _gatherers.get(key)
        if gather is None:
            gather = _RankSetGather(coordinator)
            _gatherers[key] = gather
        return gather


def spark_all_gather(
    coordinator: "GroupCoordinator", tensor: torch.Tensor
) -> torch.Tensor:
    """AllGather along dim 0 over spark_rdma (SGLANG_H3_NCCL_FREE)."""
    if coordinator.world_size == 1:
        return tensor
    if not tensor.is_cuda:
        raise ValueError("spark_all_gather takes CUDA tensors")
    return _gatherer(coordinator).all_gather(tensor)


def check_transport() -> None:
    """Raise any spark_rdma transport error of the gathers so far (synchronizes)."""
    with _lock:
        gatherers = list(_gatherers.values())
    for gather in gatherers:
        gather.check()


def check_environment() -> None:
    """SGLANG_H3_NCCL_FREE needs the attention exchange and the Sage statistics on
    spark_rdma too; otherwise they would run as device collectives on Gloo groups."""
    import os

    missing = [
        f"{key}={want}"
        for key, want, default in (
            ("SGLANG_H3_RDMA_OVERLAP", "1", "0"),
            ("SGLANG_H3_RDMA_STATS", "rdma", "nccl"),
        )
        if os.environ.get(key, default) != want
    ]
    if missing:
        raise RuntimeError(f"SGLANG_H3_NCCL_FREE requires {', '.join(missing)}")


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
    gather = _gatherer(coordinator)
    gathered = gather.all_gather(probe)
    gather.check()
    expected = torch.arange(
        coordinator.world_size, device=coordinator.device, dtype=probe.dtype
    ).repeat_interleave(64)
    if not torch.equal(gathered, expected):
        raise RuntimeError(
            f"SGLANG_H3_NCCL_FREE: spark_rdma AllGather check failed on group "
            f"{coordinator.unique_name}"
        )
