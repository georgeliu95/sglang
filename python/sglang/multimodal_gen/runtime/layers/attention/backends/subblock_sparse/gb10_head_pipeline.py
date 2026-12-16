# SPDX-License-Identifier: Apache-2.0
"""Lossless BF16 head-group RDMA overlap pipeline for MiniMax-H3 prepared Sage attention on GB10."""

from __future__ import annotations

import dataclasses
import logging
import os
import weakref
from typing import TYPE_CHECKING, Literal

import msgspec
import torch
import torch.distributed as dist

from sglang.kernels.ops.diffusion.rope.qknorm_rope_sage_pack_jit import (
    can_use_qknorm_rope_sage_pack,
    chunk_count,
    try_qknorm_rope_sage_pack_module,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.gb10_head_pipeline_kernels import (
    AlignedV2GStats,
    CakeOperands,
    PeerRows,
    finalize_aligned_stats,
    local_aligned_stats,
    quant_and_pack_strided,
    quant_kv_pack_strided,
    quant_q_pack_strided,
    scatter_bf16_output,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_row_partition import (
    RowPartition,
)

if TYPE_CHECKING:
    from spark_rdma import SlottedMesh


class QKNormRopeSpec(msgspec.Struct, frozen=True):
    """Parameters for fusing QK-RMSNorm + NeoX RoPE into Sage statistics and packing."""

    q_weight: torch.Tensor
    k_weight: torch.Tensor
    cos_sin_cache: torch.Tensor
    positions: torch.Tensor
    eps: float
    v_partials: torch.Tensor | None = None


def _lowp():
    from flashinfer.comm import _ulysses_lowp as lowp

    return lowp

LOGGER = logging.getLogger(__name__)
_STAT_FIELDS = ("k_mean_global", "v_scale_global", "q_amax_final", "k_amax_final")
# Four bands cover the ~0.3 ms statistics all-gather without delaying band 0 behind full Q quant.
_Q_EARLY_BANDS = 4
_DEFAULT_PORT = 20841
_SUPPORTED_WORLDS = (2, 4, 8)
_MIN_HW_CONNECTIONS_FOR_FLAGS = 6  # caller + 5 side streams must each get a distinct HW queue


def band_chunk_bytes(shard: int, count: int, dim: int = 128) -> int:
    """Byte size of one FlashInfer batch-1 Sage2 head-band payload (128-byte aligned)."""
    widths = (dim, dim, dim, (shard + 62) // 32 * 4, (shard + 126) // 64 * 4)
    lengths = (shard, shard, shard, 1, 1)
    raw = sum(n * count * width for n, width in zip(lengths, widths, strict=True))
    return -(-raw // 128) * 128


def band_order(local_heads: int, world: int) -> list[int]:
    """Interleave each rank's head g into band g = [g * world, (g + 1) * world)."""
    return [rank * local_heads + head for head in range(local_heads) for rank in range(world)]


def band_stats(
    stats, local_heads: int, world: int, order: torch.Tensor | None = None
) -> list:
    """Slice global Sage statistics into per-band views matching band_order."""
    idx = (
        order
        if order is not None
        else torch.tensor(band_order(local_heads, world), device=stats.k_mean_global.device)
    )
    reordered = {
        name: getattr(stats, name).index_select(1, idx).contiguous()
        for name in _STAT_FIELDS
    }
    if isinstance(stats, AlignedV2GStats):
        return [
            AlignedV2GStats(
                **{
                    name: tensor[:, g * world : (g + 1) * world].contiguous()
                    for name, tensor in reordered.items()
                }
            )
            for g in range(local_heads)
        ]
    return [
        dataclasses.replace(
            stats,
            **{
                name: tensor[:, g * world : (g + 1) * world].contiguous()
                for name, tensor in reordered.items()
            },
        )
        for g in range(local_heads)
    ]


def slot_specs(
    world: int, shape: tuple[int, int, int]
) -> list[tuple[int, Literal["all_to_all", "all_gather"]]]:
    """SlottedMesh slot descriptors: G input bands, G BF16 output bands, 1 float32 statistics row."""
    shard, heads, dim = shape
    if world not in _SUPPORTED_WORLDS or heads % world != 0 or dim != 128:
        raise ValueError(
            f"GB10 head pipeline requires world in {_SUPPORTED_WORLDS}, heads % world == 0, dim == 128; got world={world}, shape={shape}"
        )
    groups = heads // world
    in_bytes = band_chunk_bytes(shard, 1, dim)
    out_bytes = shard * dim * 2
    stats_bytes = heads * (6 * dim + 2) * 4
    specs: list[tuple[int, Literal["all_to_all", "all_gather"]]] = [
        (in_bytes, "all_to_all")
    ] * groups
    specs += [(out_bytes, "all_to_all")] * groups
    specs.append((stats_bytes, "all_gather"))
    # 2-float32 control all-gather slot (e.g. Cache-DiT early residual-diff decision),
    # sharing the pipeline's existing QPs and single efficiency-core progress thread.
    specs.append((8, "all_gather"))
    return specs


def pinned_bytes(world: int, shape: tuple[int, int, int]) -> int:
    """Host-pool bytes one PreparedHeadPipeline(world, shape) takes on each rank (shared progress thread)."""
    from spark_rdma import slotted_mesh_host_need

    return slotted_mesh_host_need(world, slot_specs(world, shape), shared_progress=True)


def _deps_mode() -> str:
    # GB10 slows concurrent GEMMs by ~30% when >=3 queues poll packed CUDA events (SysL2 slice contention);
    # flag mode avoids that when CUDA_DEVICE_MAX_CONNECTIONS gives each of the 6 streams its own HW queue.
    try:
        connections = int(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "8"))
    except ValueError:
        connections = 8
    return "flags" if connections >= _MIN_HW_CONNECTIONS_FOR_FLAGS else "events"


def _close_mesh(mesh_ref: list[SlottedMesh], device: torch.device) -> None:
    if not mesh_ref:
        return
    mesh = mesh_ref.pop()
    try:
        torch.cuda.synchronize(device)
    finally:
        mesh.close()


class PreparedHeadPipeline:
    """Reusable lossless BF16 head-group RDMA overlap pipeline for one `(group, shape, used)` geometry."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        shape: tuple[int, int, int],
        used: int,
        *,
        port: int = _DEFAULT_PORT,
        partition: RowPartition | None = None,
    ) -> None:
        from spark_rdma import SlottedMesh
        from spark_rdma.integration import StreamDeps

        self.group = group
        self.used = used
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        raw_rows, self.heads, self.dim = shape
        if self.world not in _SUPPORTED_WORLDS or self.heads % self.world != 0:
            raise ValueError("GB10 head pipeline needs equally sharded heads on 2, 4 or 8 ranks")
        if self.dim != 128:
            raise ValueError("GB10 head pipeline requires head dimension 128")

        if partition is not None:
            if partition.world != self.world:
                raise ValueError(f"RowPartition world {partition.world} != {self.world}")
            partition.validate_used(used)
            self.partition: RowPartition | None = partition
            self.capacity = partition.capacity
            self.local_rows = partition.rows(self.rank)
            self._max_rows = max(partition.counts)
            self._row_start = partition.start(self.rank)
            self._total_rows = partition.total
            offsets_tuple = partition.offsets
        else:
            self.partition = None
            self.capacity = raw_rows
            self.local_rows = raw_rows
            self._max_rows = raw_rows
            self._row_start = self.rank * raw_rows
            self._total_rows = self.world * raw_rows
            offsets_tuple = tuple(r * raw_rows for r in range(self.world + 1))
        self.shard = self.capacity
        self.shape = (self.capacity, self.heads, self.dim)

        self.local_heads = self.heads // self.world
        self.groups = self.local_heads
        self.bands = tuple((head, 1) for head in range(self.local_heads))
        self.stats_slot = 2 * self.groups
        self._output_slots = list(range(self.groups, 2 * self.groups))
        self._output_unsent = False
        self._timing_enabled = False
        self._timing_every = 4
        self._timing_call = 0
        self._prev_end_event: torch.cuda.Event | None = None
        self._timing_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self._offsets_dev = torch.tensor(offsets_tuple, dtype=torch.int32, device=device)
        self.statistics = torch.empty(
            (self.world * self.heads * (6 * self.dim + 2),),
            dtype=torch.float32,
            device=device,
        )
        self._send_stats_buf = torch.zeros(
            (self.heads * (6 * self.dim + 2),),
            dtype=torch.float32,
            device=device,
        )
        # Five side streams plus caller stay within GB10's 8 default HW connections, avoiding queue sharing.
        # Alternating odd bands onto attn_stream fills the 43 idle SMs during each 1-head 5-CTA tail wave.
        self.comm_stream = torch.cuda.Stream()
        self.input_stream = torch.cuda.Stream()
        self.receive_stream = torch.cuda.Stream()
        self.output_receive = torch.cuda.Stream()
        self.attn_stream = torch.cuda.Stream() if self.groups > 1 else None

        keys: list[object] = [
            ("join", name) for name in ("output_receive", "comm", "send", "receive")
        ]
        if self.attn_stream is not None:
            keys.extend(("caller>attn", ("join", "attn")))
        keys += [
            (kind, g)
            for g in range(self.groups)
            for kind in ("own", "ready", "computed_comm", "posted", "quant")
        ]
        self.deps = StreamDeps(keys, mode=_deps_mode(), device=device)
        self.cake = [
            CakeOperands(
                self.world,
                partition if partition is not None else raw_rows,
                count,
                used,
                device,
            )
            for _, count in self.bands
        ]
        blocks = -(-used // 64)
        self._block_sizes = torch.full((blocks,), 64, dtype=torch.int32, device=device)
        self._block_sizes[-1] = used - 64 * (blocks - 1)
        self._dense_indices = (
            torch.arange(blocks, dtype=torch.int32, device=device)
            .view(1, 1, 1, blocks)
            .expand(1, 1, blocks, blocks)
            .contiguous()
        )
        # One scratch slot per attention stream (caller for even bands, attn_stream for odd bands).
        num_attn_slots = 2 if self.attn_stream is not None else 1
        self._pool_q = [
            torch.empty((1, blocks * 4, self.dim), device=device, dtype=torch.bfloat16)
            for _ in range(num_attn_slots)
        ]
        self._pool_k = [
            torch.empty((1, blocks * 4, self.dim), device=device, dtype=torch.bfloat16)
            for _ in range(num_attn_slots)
        ]
        self._scores = [
            torch.empty((1, blocks, blocks), device=device, dtype=torch.float32)
            for _ in range(num_attn_slots)
        ]
        self._attn_out = [
            torch.empty_like(self.cake[0].q, dtype=torch.bfloat16)
            for _ in range(num_attn_slots)
        ]
        lowp = _lowp()
        self.q_early = self.local_rows % lowp.Q_GROUP == 0
        self.q_early_bands = min(_Q_EARLY_BANDS, len(self.bands))
        if self.q_early:
            self.q_scale_offset = int(
                lowp.payload_spec(
                    batch_size=1,
                    local_sequence=self.local_rows,
                    num_heads=self.world,
                    head_dim=self.dim,
                    world_size=self.world,
                )["q_scale_offset"]
            )

        specs = slot_specs(self.world, self.shape)
        self.mesh = SlottedMesh(
            group,
            specs,
            base_port=port,
            progress_group=port,
        )
        self._mesh_ref = [self.mesh]
        self._release = weakref.finalize(self, _close_mesh, self._mesh_ref, device)
        self._release.atexit = False

        for slot_idx in range(len(specs)):
            self.mesh.send_slot(slot_idx).zero_()
            self.mesh.recv_slot(slot_idx).zero_()
        torch.cuda.current_stream(device).synchronize()

        self.send_band = [self.mesh.send_slot(g) for g in range(self.groups)]
        self.recv_band = [self.mesh.recv_slot(g) for g in range(self.groups)]
        self.send_out_band = [
            self.mesh.send_slot(self.groups + g).view(torch.int32)
            for g in range(self.groups)
        ]
        self.recv_out_band = [
            self.mesh.recv_slot(self.groups + g).view(torch.int32)
            for g in range(self.groups)
        ]
        self.recv_outputs = {
            peer: [self.mesh.recv_peer(self.groups + g, peer) for g in range(self.groups)]
            for peer in self.mesh.arrival_order
        }
        self.send_stats = self.mesh.send_slot(self.stats_slot).view(torch.float32)
        self.recv_stats = {
            peer: self.mesh.recv_peer(self.stats_slot, peer).view(torch.float32)
            for peer in self.mesh.arrival_order
        }
        self.control_slot = self.stats_slot + 1
        self.band_order = torch.tensor(
            band_order(self.local_heads, self.world), device=device
        )
        self._send_band_ptrs = torch.tensor(
            [band.data_ptr() for band in self.send_band],
            dtype=torch.int64,
            device=device,
        )
        self._recv_out_band_ptrs = torch.tensor(
            [band.data_ptr() for band in self.recv_out_band],
            dtype=torch.int64,
            device=device,
        )
        self._recv_out_peer_stride_bytes = (
            self.recv_out_band[0].stride(0) * self.recv_out_band[0].element_size()
        )
        self._recv_out_all_band_eligible = all(
            band.is_contiguous()
            and band.data_ptr() % 16 == 0
            and band.stride(0) * band.element_size() == self._recv_out_peer_stride_bytes
            for band in self.recv_out_band
        ) and self._recv_out_peer_stride_bytes % 16 == 0
        self._own_out = torch.empty(
            (self.capacity, self.local_heads, self.dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self._own_out_i32 = self._own_out.view(self.capacity, -1).view(torch.int32)
        self._k_partial = torch.empty(
            (self.heads, chunk_count(self.local_rows), self.dim),
            dtype=torch.float32,
            device=device,
        )
        self._v_partial = torch.empty_like(self._k_partial)
        self._send_stats_local = torch.empty(
            (self.heads * (6 * self.dim + 2),),
            dtype=torch.float32,
            device=device,
        )
        self._k_mean_global = torch.empty(
            (1, self.heads, self.dim),
            dtype=torch.bfloat16,
            device=device,
        )
        self._v_scale_global = torch.empty(
            (1, self.heads, self.dim),
            dtype=torch.float32,
            device=device,
        )
        self._q_boundary_final = torch.empty(
            (self.heads, 2),
            dtype=torch.float32,
            device=device,
        )
        self._k_boundary_final = torch.empty(
            (self.heads, 2),
            dtype=torch.float32,
            device=device,
        )
        self._use_strided_pack = self.partition is not None and not (
            self.partition.uniform() and self.local_rows == self.capacity
        )
        if self.partition is not None:
            self._verify_partition_agreement(self.partition)
        LOGGER.info(
            "GB10 head-group RDMA pipeline active rank=%s world=%s bands=%s rows=%s cap=%s O=bf16 pinned_bytes=%s",
            self.rank,
            self.world,
            self.groups,
            self.local_rows,
            self.capacity,
            pinned_bytes(self.world, self.shape),
        )

    def _verify_partition_agreement(self, partition: RowPartition) -> None:
        gathered: list[tuple[int, ...] | None] = [None] * self.world
        dist.all_gather_object(gathered, partition.offsets, group=self.group)
        if any(offsets != partition.offsets for offsets in gathered):
            raise ValueError(
                f"RowPartition offsets disagree across ranks: {gathered}"
            )

    def set_partition(self, partition: RowPartition) -> None:
        """Switch to a new RowPartition sharing the same capacity without rebuilding RDMA QPs."""
        if partition.world != self.world:
            raise ValueError(f"RowPartition world {partition.world} != {self.world}")
        if partition.capacity != self.capacity:
            raise ValueError(
                f"RowPartition capacity {partition.capacity} != pipeline capacity {self.capacity}"
            )
        partition.validate_used(self.used)
        if partition == self.partition:
            return
        self._verify_partition_agreement(partition)
        self._wait_output_sent(torch.cuda.current_stream(self.device))
        self.partition = partition
        self.local_rows = partition.rows(self.rank)
        self._max_rows = max(partition.counts)
        self._row_start = partition.start(self.rank)
        self._total_rows = partition.total
        self._offsets_dev = partition.offsets_tensor(device=self.device, dtype=torch.int32)
        need_chunks = chunk_count(self.local_rows)
        if self._k_partial.shape[1] != need_chunks:
            self._k_partial = torch.empty(
                (self.heads, need_chunks, self.dim),
                dtype=torch.float32,
                device=self.device,
            )
            self._v_partial = torch.empty_like(self._k_partial)
        self._use_strided_pack = not (
            partition.uniform() and self.local_rows == self.capacity
        )
        lowp = _lowp()
        self.q_early = self.local_rows % lowp.Q_GROUP == 0
        if self.q_early and not self._use_strided_pack:
            self.q_scale_offset = int(
                lowp.payload_spec(
                    batch_size=1,
                    local_sequence=self.local_rows,
                    num_heads=self.world,
                    head_dim=self.dim,
                    world_size=self.world,
                )["q_scale_offset"]
            )
        for c in self.cake:
            c.set_partition(partition)
        torch.cuda.current_stream(self.device).synchronize()

    def begin_request_timing(self, *, sample_every: int = 4) -> None:
        self._timing_enabled = True
        self._timing_every = max(1, int(sample_every))
        self._timing_call = 0
        self._prev_end_event = None
        self._timing_pairs.clear()

    def note_step_boundary(self) -> None:
        self._prev_end_event = None

    def finish_request_timing(self) -> list[float]:
        self._timing_enabled = False
        self._prev_end_event = None
        pairs = self._timing_pairs
        self._timing_pairs = []
        if not pairs:
            return []
        torch.cuda.synchronize(self.device)
        return [float(start.elapsed_time(end)) for start, end in pairs]

    def close(self) -> None:
        if self._release.alive and self._output_unsent:
            try:
                self._wait_output_sent(torch.cuda.current_stream(self.device))
            except Exception:
                self.mesh.fail()
        self._release()

    def _post_statistics(self, send: torch.Tensor) -> None:
        caller = torch.cuda.current_stream()
        gathered = self.statistics.view(self.world, -1)
        local = send.reshape(-1)
        gathered[self.rank].copy_(local)
        self.send_stats.copy_(local)
        self.mesh.post(self.stats_slot, caller)

    def _wait_statistics(self) -> None:
        caller = torch.cuda.current_stream()
        gathered = self.statistics.view(self.world, -1)
        for peer in self.mesh.arrival_order:
            self.mesh.wait(self.stats_slot, caller, peers=(peer,))
            gathered[peer].copy_(self.recv_stats[peer])

    def _quantize_q_bands(self, q4: torch.Tensor, q_amax: torch.Tensor) -> None:
        q_bands = q_amax.index_select(1, self.band_order)
        if self._use_strided_pack:
            for g, (start, _) in enumerate(self.bands[: self.q_early_bands]):
                quant_q_pack_strided(
                    q4[:, :, slice(start, None, self.local_heads)],
                    q_bands[:, g * self.world : (g + 1) * self.world],
                    self.send_band[g],
                    self.world,
                )
            return
        lowp = _lowp()
        module, pdl = lowp.get_ulysses_lowp_module(), lowp._resolve_pdl(None, q4)
        for g, (start, _) in enumerate(self.bands[: self.q_early_bands]):
            out = self.send_band[g]
            out[:, self.q_scale_offset :].zero_()
            module.ulysses_lowp_quant_q_int8_pack(
                q4[:, :, slice(start, None, self.local_heads)],
                q_bands[:, g * self.world : (g + 1) * self.world],
                out,
                self.rank,
                self.world,
                pdl,
            )

    def _quantize_band(
        self, g: int, q4: torch.Tensor, k4: torch.Tensor, v4: torch.Tensor, stats
    ) -> None:
        heads = slice(self.bands[g][0], None, self.local_heads)
        if self._use_strided_pack:
            if self.q_early and g < self.q_early_bands:
                quant_kv_pack_strided(
                    k4[:, :, heads],
                    v4[:, :, heads],
                    stats.k_mean_global,
                    stats.k_amax_final,
                    stats.v_scale_global,
                    self.send_band[g],
                    self.world,
                )
            else:
                quant_and_pack_strided(
                    q4[:, :, heads],
                    k4[:, :, heads],
                    v4[:, :, heads],
                    stats,
                    self.send_band[g],
                    self.world,
                )
            return
        lowp = _lowp()
        if self.q_early and g < self.q_early_bands:
            lowp.get_ulysses_lowp_module().ulysses_lowp_quant_kv_int8_fp8_pack(
                k4[:, :, heads],
                v4[:, :, heads],
                stats.k_mean_global,
                stats.k_amax_final,
                stats.v_scale_global,
                self.send_band[g],
                self.rank,
                self.world,
                lowp._resolve_pdl(None, k4),
            )
        else:
            lowp.quant_and_pack(
                q4[:, :, heads],
                k4[:, :, heads],
                v4[:, :, heads],
                stats,
                out=self.send_band[g],
            )

    def _wait_output_sent(self, stream: torch.cuda.Stream) -> None:
        if not self._output_unsent:
            return
        self.mesh.wait_sent(self._output_slots, stream)
        self._output_unsent = False

    def _wait_output_peer(
        self, peer: int, g: int, stream: torch.cuda.Stream
    ) -> None:
        slot = self.groups + g
        if self.mesh.wait_arrivals(slot, stream, peers=(peer,)):
            self._output_unsent = True
        else:
            self.mesh.wait(slot, stream, peers=(peer,))

    def _wait_output_band(self, g: int, stream: torch.cuda.Stream) -> None:
        slot = self.groups + g
        if self.mesh.wait_arrivals(slot, stream):
            self._output_unsent = True
        else:
            self.mesh.wait(slot, stream)

    def _attn_slot(self, g: int) -> int:
        return 0 if self.attn_stream is None else (g & 1)

    def _prepare_band(
        self,
        g: int,
        schedule,
        mask: torch.Tensor | None,
        routed: bool,
        softmax_scale: float,
        cuda_mod=None,
    ) -> tuple:
        import math

        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.cake_prepost_kernels import (
            mixed_row_indices,
            route_prequantized,
        )
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.kernels import (
            fused_scores,
            fused_topk,
        )

        blocks = -(-self.used // 64)
        cake = self.cake[g]
        sizes = self._block_sizes
        counts = None
        if cuda_mod is not None and cake.count == 1:
            if routed and schedule.n_q == 4 and schedule.n_k == 4:
                slot = self._attn_slot(g)
                pq = self._pool_q[slot]
                pk = self._pool_k[slot]
                if self._use_strided_pack:
                    cuda_mod.wire_to_cake_pool_partition(
                        self.recv_band[g],
                        self.send_band[g],
                        cake.q.view(torch.uint8),
                        cake.k.view(torch.uint8),
                        cake.v.view(torch.uint8),
                        cake.q_scale,
                        cake.k_scale,
                        pq,
                        pk,
                        self._offsets_dev,
                        self.capacity,
                        self._total_rows,
                        self.used,
                        self.rank,
                        softmax_scale * 1.4426950408889634,
                    )
                else:
                    cuda_mod.wire_to_cake_pool(
                        self.recv_band[g],
                        self.send_band[g],
                        cake.q.view(torch.uint8),
                        cake.k.view(torch.uint8),
                        cake.v.view(torch.uint8),
                        cake.q_scale,
                        cake.k_scale,
                        pq,
                        pk,
                        self.capacity,
                        self.used,
                        self.rank,
                        softmax_scale * 1.4426950408889634,
                    )
                cq, ck, cv, cqs, cks = (
                    cake.q,
                    cake.k,
                    cake.v,
                    cake.q_scale,
                    cake.k_scale,
                )
                scores = self._scores[slot]
                n_valid = -(-self.used // 16)
                fused_scores(
                    pq,
                    pk,
                    scores,
                    n_k=4,
                    n_valid=n_valid,
                    n_q=4,
                    m_valid=n_valid,
                )
                topk = min(
                    blocks,
                    -(-max(1, math.ceil((1 - schedule.sparsity) * blocks)) // 8) * 8,
                )
                index = fused_topk(scores.reshape(-1, blocks), topk).view(
                    1, 1, blocks, topk
                )
                if mask is not None:
                    index, counts = mixed_row_indices(index, mask, blocks)
                    topk = blocks
                return (cq, ck, cv, cqs, cks, index, topk, sizes, counts)
            if self._use_strided_pack:
                cuda_mod.wire_to_cake_partition(
                    self.recv_band[g],
                    self.send_band[g],
                    cake.q.view(torch.uint8),
                    cake.k.view(torch.uint8),
                    cake.v.view(torch.uint8),
                    cake.q_scale,
                    cake.k_scale,
                    self._offsets_dev,
                    self.capacity,
                    self._total_rows,
                    self.used,
                    self.rank,
                )
            else:
                cuda_mod.wire_to_cake(
                    self.recv_band[g],
                    self.send_band[g],
                    cake.q.view(torch.uint8),
                    cake.k.view(torch.uint8),
                    cake.v.view(torch.uint8),
                    cake.q_scale,
                    cake.k_scale,
                    self.capacity,
                    self.used,
                    self.rank,
                )
            cq, ck, cv, cqs, cks = (
                cake.q,
                cake.k,
                cake.v,
                cake.q_scale,
                cake.k_scale,
            )
        else:
            cq, ck, cv, cqs, cks = cake.fill(
                self.recv_band[g], self.send_band[g], self.rank
            )
        if routed:
            index, topk = route_prequantized(
                cq.permute(0, 2, 1, 3),
                ck.permute(0, 2, 1, 3),
                cks,
                self.used,
                schedule.n_q,
                schedule.n_k,
                schedule.sparsity,
                softmax_scale,
            )
            if mask is not None:
                index, counts = mixed_row_indices(index, mask, blocks)
                topk = blocks
        else:
            index = self._dense_indices
            topk = blocks
        return (cq, ck, cv, cqs, cks, index, topk, sizes, counts)

    def _attend(
        self,
        prepared: tuple,
        v_scale: torch.Tensor,
        softmax_scale: float,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.prepared_sage_attention import (
            load_bsa_attn_sm120_blk64_sage_fwd,
        )

        cq, ck, cv, cqs, cks, index, topk, sizes, counts = prepared
        sage_fwd = load_bsa_attn_sm120_blk64_sage_fwd()
        out_buf = (
            out
            if out is not None and out.shape == cq.shape
            else torch.empty_like(cq, dtype=torch.bfloat16)
        )
        return sage_fwd(
            cq,
            ck,
            cv,
            cqs,
            cks,
            v_scale,
            index,
            topk,
            block_sizes=sizes,
            q2k_block_nums=counts,
            softmax_scale=softmax_scale,
            out=out_buf,
            uniform_block_count=counts is None,
            contiguous_block_indices=False,
            backend="cake",
        )

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        softmax_scale: float,
        mask: torch.Tensor | None,
        layer_enabled: bool,
        *,
        schedule=None,
        routed: bool | None = None,
        qknorm_rope: QKNormRopeSpec | None = None,
        return_token_fp8: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        from spark_rdma.integration import RowCopyBatch

        if schedule is None:
            from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
                SubBlockSparseSchedule,
            )

            schedule = SubBlockSparseSchedule.from_server_args()
        if routed is None:
            routed = bool(layer_enabled and self.used >= schedule.min_seq_len)

        self.mesh.check()
        if int(q.shape[0]) != self.local_rows:
            raise ValueError(
                f"q rows {int(q.shape[0])} != partition local_rows {self.local_rows}"
            )
        fused_mod = None
        if qknorm_rope is not None and can_use_qknorm_rope_sage_pack(
            q,
            k,
            v,
            qknorm_rope.q_weight,
            qknorm_rope.k_weight,
            qknorm_rope.cos_sin_cache,
            qknorm_rope.positions,
        ):
            fused_mod = try_qknorm_rope_sage_pack_module()
        out_quant_mod = None
        if (
            return_token_fp8
            and torch.version.hip is None
            and not torch.compiler.is_compiling()
            and self.heads <= 64
            and self.dim == 128
            and q.dtype == torch.bfloat16
        ):
            out_quant_mod = (
                fused_mod
                if fused_mod is not None
                else try_qknorm_rope_sage_pack_module()
            )
        cuda_band_mod = (
            fused_mod
            if fused_mod is not None
            else (
                out_quant_mod
                if out_quant_mod is not None
                else (
                    try_qknorm_rope_sage_pack_module()
                    if torch.version.hip is None
                    and not torch.compiler.is_compiling()
                    and q.dtype == torch.bfloat16
                    else None
                )
            )
        )

        caller = torch.cuda.current_stream()
        if self._timing_enabled and self._prev_end_event is not None:
            start_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record(caller)
            self._timing_pairs.append((self._prev_end_event, start_ev))
            self._prev_end_event = None

        comm = self.comm_stream
        send_stream = self.input_stream
        receive_stream = self.receive_stream
        arrive_stream = self.output_receive
        deps = self.deps

        try:
            if qknorm_rope is not None and fused_mod is None:
                from sglang.kernels.ops.diffusion import fused_inplace_qknorm_rope

                fused_inplace_qknorm_rope(
                    q,
                    k,
                    qknorm_rope.q_weight,
                    qknorm_rope.k_weight,
                    qknorm_rope.cos_sin_cache,
                    qknorm_rope.positions,
                    is_neox=True,
                    eps=qknorm_rope.eps,
                    head_dim=self.dim,
                    rope_dim=qknorm_rope.cos_sin_cache.shape[-1],
                    round_norm_before_rope=True,
                )
            if fused_mod is not None:
                assert qknorm_rope is not None
                mod = fused_mod
                v_partials = qknorm_rope.v_partials
                use_ext_v_partials = (
                    v_partials is not None
                    and v_partials.is_cuda
                    and v_partials.device == q.device
                    and v_partials.dtype == torch.float32
                    and v_partials.is_contiguous()
                    and v_partials.ndim == 2
                    and v_partials.shape[0] > 0
                    and v_partials.shape[1] == self.heads * self.dim
                )
                if self._use_strided_pack:
                    if use_ext_v_partials:
                        assert v_partials is not None
                        mod.kv_stats_from_v_partials_and_q_boundary_partition(
                            q,
                            k,
                            v,
                            qknorm_rope.q_weight,
                            qknorm_rope.k_weight,
                            qknorm_rope.cos_sin_cache,
                            qknorm_rope.positions,
                            self._send_band_ptrs,
                            self._k_partial,
                            v_partials,
                            self._send_stats_local,
                            self.rank,
                            self.world,
                            self.used,
                            self._row_start,
                            self.capacity,
                            qknorm_rope.eps,
                        )
                    else:
                        mod.kv_stats_and_q_boundary_partition(
                            q,
                            k,
                            v,
                            qknorm_rope.q_weight,
                            qknorm_rope.k_weight,
                            qknorm_rope.cos_sin_cache,
                            qknorm_rope.positions,
                            self._send_band_ptrs,
                            self._k_partial,
                            self._v_partial,
                            self._send_stats_local,
                            self.rank,
                            self.world,
                            self.used,
                            self._row_start,
                            self.capacity,
                            qknorm_rope.eps,
                        )
                    self._post_statistics(self._send_stats_local)
                    mod.q_interior_pack_partition(
                        q,
                        qknorm_rope.q_weight,
                        qknorm_rope.cos_sin_cache,
                        qknorm_rope.positions,
                        self._send_band_ptrs,
                        self.rank,
                        self.world,
                        self.used,
                        self._row_start,
                        self.capacity,
                        qknorm_rope.eps,
                    )
                    self._wait_statistics()
                    mod.finalize_and_pack_q_boundary_partition(
                        self.statistics,
                        q,
                        self._send_band_ptrs,
                        self._k_mean_global,
                        self._v_scale_global,
                        self._q_boundary_final,
                        self._k_boundary_final,
                        self._offsets_dev,
                        self.rank,
                        self.world,
                        self.used,
                        self._row_start,
                        self.capacity,
                    )
                else:
                    if use_ext_v_partials:
                        assert v_partials is not None
                        mod.kv_stats_from_v_partials_and_q_boundary(
                            q,
                            k,
                            v,
                            qknorm_rope.q_weight,
                            qknorm_rope.k_weight,
                            qknorm_rope.cos_sin_cache,
                            qknorm_rope.positions,
                            self._send_band_ptrs,
                            self._k_partial,
                            v_partials,
                            self._send_stats_local,
                            self.rank,
                            self.world,
                            self.used,
                            qknorm_rope.eps,
                        )
                    else:
                        mod.kv_stats_and_q_boundary(
                            q,
                            k,
                            v,
                            qknorm_rope.q_weight,
                            qknorm_rope.k_weight,
                            qknorm_rope.cos_sin_cache,
                            qknorm_rope.positions,
                            self._send_band_ptrs,
                            self._k_partial,
                            self._v_partial,
                            self._send_stats_local,
                            self.rank,
                            self.world,
                            self.used,
                            qknorm_rope.eps,
                        )
                    self._post_statistics(self._send_stats_local)
                    # Overlap interior Q norm+RoPE+amax+INT8 packing with the in-flight RDMA stats AllGather.
                    mod.q_interior_pack(
                        q,
                        qknorm_rope.q_weight,
                        qknorm_rope.cos_sin_cache,
                        qknorm_rope.positions,
                        self._send_band_ptrs,
                        self.rank,
                        self.world,
                        self.used,
                        qknorm_rope.eps,
                    )
                    self._wait_statistics()
                    mod.finalize_and_pack_q_boundary(
                        self.statistics,
                        q,
                        self._send_band_ptrs,
                        self._k_mean_global,
                        self._v_scale_global,
                        self._q_boundary_final,
                        self._k_boundary_final,
                        self.rank,
                        self.world,
                        self.used,
                    )
                v_scale_global = self._v_scale_global

                self._wait_output_sent(caller)
                own_tokens = []
                for g in range(self.groups):
                    if self._use_strided_pack:
                        mod.quant_kv_fused_band_partition(
                            k,
                            v,
                            self._k_mean_global,
                            self._k_boundary_final,
                            self._v_scale_global,
                            self.send_band[g],
                            g,
                            self.rank,
                            self.world,
                            self.used,
                            self._row_start,
                            self.capacity,
                        )
                    else:
                        mod.quant_kv_fused_band(
                            k,
                            v,
                            self._k_mean_global,
                            self._k_boundary_final,
                            self._v_scale_global,
                            self.send_band[g],
                            g,
                            self.rank,
                            self.world,
                            self.used,
                        )
                    deps.link(("quant", g), caller, send_stream)
                    self.mesh.post(g, send_stream)
                    own_tokens.append(deps.signal(("own", g), send_stream))
            else:
                # Zero trailing padding rows beyond the global live prefix before local_stats, matching sage_ulysses.py.
                local_used = max(0, min(self.local_rows, self.used - self._row_start))
                if local_used < self.local_rows:
                    q[local_used:].zero_()
                    k[local_used:].zero_()
                    v[local_used:].zero_()
                q4, k4, v4 = q[None], k[None], v[None]
                lowp = _lowp()
                if self._use_strided_pack:
                    q_amax_local = local_aligned_stats(
                        q4, k4, v4, lowp, self._send_stats_buf
                    )
                    self._post_statistics(self._send_stats_buf)
                    if self.q_early:
                        self._quantize_q_bands(q4, q_amax_local)
                    self._wait_statistics()
                    stats = finalize_aligned_stats(
                        self.statistics,
                        q_amax_local,
                        k4,
                        lowp,
                        world=self.world,
                        used=self.used,
                        local_used=local_used,
                    )
                else:
                    send_stats_local, context = lowp.local_stats(
                        q4,
                        k4,
                        v4,
                        rank=self.rank,
                        world_size=self.world,
                        used_sequence=self.used,
                    )
                    self._post_statistics(send_stats_local)
                    if self.q_early:
                        self._quantize_q_bands(q4, context.q_amax)
                    self._wait_statistics()
                    stats = lowp.finalize_stats(self.statistics, context, k4)
                v_scale_global = stats.v_scale_global

                self._wait_output_sent(caller)
                own_tokens = []
                per_band = band_stats(
                    stats, self.local_heads, self.world, self.band_order
                )
                for g in range(self.groups):
                    self._quantize_band(g, q4, k4, v4, per_band[g])
                    deps.link(("quant", g), caller, send_stream)
                    self.mesh.post(g, send_stream)
                    own_tokens.append(deps.signal(("own", g), send_stream))

            ready_tokens = []
            with torch.cuda.stream(receive_stream):
                for g in range(self.groups):
                    deps.wait(("own", g), receive_stream, own_tokens[g])
                    self.mesh.wait(g, receive_stream)
                    ready_tokens.append(deps.signal(("ready", g), receive_stream))

            fuse_all_out_bands = (
                out_quant_mod is not None and self._recv_out_all_band_eligible
            )
            output: torch.Tensor | None = None
            output_i32: torch.Tensor
            if fuse_all_out_bands:
                output_i32 = self._own_out_i32[: self.local_rows]
            else:
                output = torch.empty(
                    (self.local_rows, self.heads, self.dim),
                    device=q.device,
                    dtype=q.dtype,
                )
                output.record_stream(arrive_stream)
                if self.attn_stream is not None:
                    output.record_stream(self.attn_stream)
                output_i32 = output.view(self.local_rows, -1).view(torch.int32)
            output_q: torch.Tensor | None = None
            output_s: torch.Tensor | None = None
            if out_quant_mod is not None:
                output_q = torch.empty(
                    (self.local_rows, self.heads * self.dim),
                    device=q.device,
                    dtype=torch.float8_e4m3fn,
                )
                output_s = torch.empty(
                    (self.local_rows, 1), device=q.device, dtype=torch.float32
                )
                output_q.record_stream(arrive_stream)
                output_s.record_stream(arrive_stream)
            if self.attn_stream is not None:
                v_scale_global.record_stream(self.attn_stream)
                if mask is not None:
                    mask.record_stream(self.attn_stream)
                deps.link("caller>attn", caller, self.attn_stream)
            row_bytes = self.heads * self.dim * q.element_size()

            for g, (head_start, count) in enumerate(self.bands):
                start = self.rank * self.local_heads + head_start
                width_words = count * self.dim // 2
                attend_on = (
                    caller
                    if self.attn_stream is None or g % 2 == 0
                    else self.attn_stream
                )
                with torch.cuda.stream(attend_on):
                    deps.wait(("ready", g), attend_on, ready_tokens[g])
                    band = self._prepare_band(
                        g, schedule, mask, routed, softmax_scale, cuda_mod=cuda_band_mod
                    )
                    vs = v_scale_global[:, start : start + count].contiguous()
                    attn = self._attend(
                        band,
                        vs,
                        softmax_scale,
                        out=self._attn_out[self._attn_slot(g)],
                    )
                    del band

                    own_col = (
                        head_start * (self.dim // 2)
                        if fuse_all_out_bands
                        else (self.rank * self.local_heads + head_start)
                        * (self.dim // 2)
                    )
                    scatter_bf16_output(
                        attn,
                        output_i32,
                        self.send_out_band[g],
                        offsets=self._offsets_dev,
                        max_rows=self._max_rows,
                        own_col=own_col,
                        own_rank=self.rank,
                        used=self.used,
                        width_words=width_words,
                    )
                    produced_comm = deps.signal(("computed_comm", g), attend_on)
                with torch.cuda.stream(comm):
                    deps.wait(("computed_comm", g), comm, produced_comm)
                    self.mesh.post(self.groups + g, comm)
                    posted = deps.signal(("posted", g), comm)

                width_bytes = count * self.dim * q.element_size()
                with torch.cuda.stream(arrive_stream):
                    deps.wait(("posted", g), arrive_stream, posted)
                    if fuse_all_out_bands:
                        self._wait_output_band(g, arrive_stream)
                        if g == len(self.bands) - 1:
                            assert (
                                out_quant_mod is not None
                                and output_q is not None
                                and output_s is not None
                            )
                            out_quant_mod.gather_all_bands_quant_fp8(
                                self._own_out[: self.local_rows],
                                self._recv_out_band_ptrs,
                                output_q.view(torch.uint8),
                                output_s,
                                self._recv_out_peer_stride_bytes,
                                self.rank,
                                self.world,
                            )
                    elif g == len(self.bands) - 1:
                        for peer in self.mesh.arrival_order:
                            self._wait_output_peer(peer, g, arrive_stream)
                        assert output is not None
                        if out_quant_mod is not None:
                            assert output_q is not None and output_s is not None
                            out_quant_mod.gather_final_band_quant_fp8(
                                output,
                                self.recv_out_band[g].view(torch.bfloat16),
                                output_q.view(torch.uint8),
                                output_s,
                                self.rank,
                                self.world,
                            )
                        else:
                            PeerRows(
                                self.recv_out_band[g],
                                output_i32,
                                self.local_rows,
                                width_words,
                                head_start * (self.dim // 2),
                                self.local_heads * (self.dim // 2),
                                self.rank,
                            ).submit()
                    else:
                        assert output is not None
                        for peer in self.mesh.arrival_order:
                            self._wait_output_peer(peer, g, arrive_stream)
                            col_bytes = (
                                (peer * self.local_heads + head_start)
                                * self.dim
                                * output.element_size()
                            )
                            RowCopyBatch(
                                [
                                    (
                                        output,
                                        col_bytes,
                                        self.recv_outputs[peer][g],
                                        0,
                                        width_bytes,
                                        self.local_rows,
                                        width_bytes,
                                        row_bytes,
                                    )
                                ]
                            ).submit(arrive_stream)

            joins: list[tuple[str, torch.cuda.Stream]] = [
                ("output_receive", arrive_stream),
                ("comm", comm),
                ("send", send_stream),
                ("receive", receive_stream),
            ]
            if self.attn_stream is not None:
                joins.append(("attn", self.attn_stream))
            for name, stream in joins:
                deps.link(("join", name), stream, caller)
            if self._timing_enabled:
                if self._timing_call % self._timing_every == 0:
                    end_ev = torch.cuda.Event(enable_timing=True)
                    end_ev.record(caller)
                    self._prev_end_event = end_ev
                self._timing_call += 1
            self.mesh.check()
            if output_q is not None and output_s is not None:
                return (output_q, output_s)
            assert output is not None
            return output
        except BaseException:
            # Propagate any rank-local kernel/submission failure to peers so they do not wait forever.
            self.mesh.fail()
            raise


_active: PreparedHeadPipeline | None = None
_pending_timing_every: int | None = None


class _SlottedControlCarrier:
    """Thin view of PreparedHeadPipeline's 8-byte all_gather slot for async D2H control exchanges."""

    __slots__ = ("_mesh", "_slot", "rank")

    def __init__(self, mesh, slot: int, rank: int) -> None:
        self._mesh = mesh
        self._slot = slot
        self.rank = rank

    def send(self) -> torch.Tensor:
        return self._mesh.send_slot(self._slot)

    def recv(self) -> torch.Tensor:
        return self._mesh.recv_slot(self._slot)

    def post(self, stream: torch.cuda.Stream) -> None:
        self._mesh.post(self._slot, stream)

    def wait(self, stream: torch.cuda.Stream) -> None:
        self._mesh.wait(self._slot, stream)

    def check(self) -> None:
        self._mesh.check()

    def fail(self) -> None:
        self._mesh.fail()


def active_pipeline() -> PreparedHeadPipeline | None:
    return _active if (_active is not None and _active._release.alive) else None


def active_control_mesh(ranks: tuple[int, ...]) -> _SlottedControlCarrier | None:
    """Return the active PreparedHeadPipeline's 2-float control slot when it spans `ranks`."""
    inst = active_pipeline()
    if inst is None or tuple(dist.get_process_group_ranks(inst.group)) != ranks:
        return None
    return _SlottedControlCarrier(inst.mesh, inst.control_slot, inst.rank)


def begin_request_timing(*, sample_every: int = 4) -> None:
    global _pending_timing_every
    _pending_timing_every = max(1, int(sample_every))
    inst = active_pipeline()
    if inst is not None:
        inst.begin_request_timing(sample_every=_pending_timing_every)


def note_step_boundary() -> None:
    inst = active_pipeline()
    if inst is not None:
        inst.note_step_boundary()


def finish_request_timing() -> list[float]:
    global _pending_timing_every
    _pending_timing_every = None
    inst = active_pipeline()
    if inst is None:
        return []
    return inst.finish_request_timing()


def _serves(
    group: dist.ProcessGroup, shape: tuple[int, int, int], used: int
) -> bool:
    return (
        _active is not None
        and _active.group is group
        and (_active.shape, _active.used) == (shape, used)
        and _active._release.alive
    )


def release_unless(
    group: dist.ProcessGroup,
    shape: tuple[int, int, int],
    used: int,
    *,
    partition: RowPartition | None = None,
) -> int:
    global _active
    cap_shape = (
        (partition.capacity, shape[1], shape[2]) if partition is not None else shape
    )
    if _serves(group, cap_shape, used):
        if partition is not None:
            assert _active is not None
            _active.set_partition(partition)
        return 0
    if _active is not None:
        _active.close()
        _active = None
    return pinned_bytes(dist.get_world_size(group), cap_shape)


def pipeline(
    group: dist.ProcessGroup,
    shape: tuple[int, int, int],
    used: int,
    *,
    partition: RowPartition | None = None,
) -> PreparedHeadPipeline:
    global _active
    cap_shape = (
        (partition.capacity, shape[1], shape[2]) if partition is not None else shape
    )
    if _serves(group, cap_shape, used):
        assert _active is not None
        if partition is not None:
            _active.set_partition(partition)
        return _active
    release_unless(group, shape, used, partition=partition)
    _active = PreparedHeadPipeline(group, cap_shape, used, partition=partition)
    if _pending_timing_every is not None:
        _active.begin_request_timing(sample_every=_pending_timing_every)
    return _active


def check_active() -> None:
    if _active is not None and _active._release.alive:
        _active.mesh.check()


def forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    used: int,
    softmax_scale: float,
    mask: torch.Tensor | None,
    layer_enabled: bool = True,
    schedule=None,
    routed: bool | None = None,
    qknorm_rope: QKNormRopeSpec | None = None,
    return_token_fp8: bool = False,
    partition: RowPartition | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    global _active
    from sglang.multimodal_gen.runtime.distributed.parallel_state import get_sp_group

    group = get_sp_group().ulysses_group
    shape = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]))
    inst = pipeline(group, shape, used, partition=partition)
    try:
        return inst.run(
            q,
            k,
            v,
            softmax_scale,
            mask,
            layer_enabled,
            schedule=schedule,
            routed=routed,
            qknorm_rope=qknorm_rope,
            return_token_fp8=return_token_fp8,
        )
    except BaseException:
        if _active is inst:
            _active = None
            inst.close()
        raise
