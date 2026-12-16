# SPDX-License-Identifier: Apache-2.0
"""Device collectives without NCCL for the GB10 delivery (SGLANG_H3_NCCL_FREE).

The process groups are Gloo there. H3's device collectives go over spark_rdma
(gl-kernel-lab/spark-rdma: RDMA through registered host memory, stream-ordered,
set up on a Gloo group of the same ranks):

- every Ulysses exchange of an attention layer goes over a spark_rdma.MeshExchange
  (one RdmaTransport per peer, posted and awaited on the caller's stream), the
  primitive the delivery's attention exchange uses: the QKV payload inside
  FlashInfer's UlyssesCommunicator and the attention output of usp.py zero-copy
  (FlashInfer packs into the mesh's registered send region and unpacks from its
  receive region through SparkUlyssesCollectives.exchange_buffers; the Sage
  attention writes its output straight into the output mesh's send region,
  spark_output_buffer, and the head merge reads the receive region), the Sage
  statistics gather and any other exchange by a copy in and out of the
  regions. The same kernels and bytes as the NCCL path. No
  SparkCommunicator runs per layer: its side streams, queued ahead by the host,
  would hold GB10's hardware queues under the layer's GEMMs;
- the SP logits AllGather of each denoise step and the VAE decode tile
  AllGather, on one spark_rdma.AllGather per set of ranks (exact-size or sliced
  communicators, idle backoff; the VAE gather gates the host).

Communicators are created on first use, on every rank in the same order (the
model runs the same collectives everywhere), with ports from
SGLANG_H3_SPARK_COLLECTIVES_PORT on, and live as long as the process.

Nothing here blocks the host per call (a wait would cost the step loop its CPU
run-ahead): check_transport() raises any transport error, once per request
where the host synchronizes anyway (end of the video decode).
"""

from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from sglang.multimodal_gen import envs

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
        GroupCoordinator,
    )

_SUPPORTED_WORLDS = (2, 4, 8)
_lock = threading.RLock()
_next_port: list[int] = []
_gathers: dict[tuple[int, ...], Any] = {}  # ranks -> spark_rdma.AllGather
_meshes: dict[tuple, Any] = {}  # (ranks, block bytes, op) -> spark_rdma.MeshExchange
# One progress thread polls every mesh transport of this process (spark_rdma progress group).
_MESH_PROGRESS_GROUP = 1


def nccl_free() -> bool:
    return bool(envs.SGLANG_H3_NCCL_FREE)


def _library():
    try:
        import spark_rdma
    except ImportError as exc:
        raise RuntimeError(
            "SGLANG_H3_NCCL_FREE needs spark_rdma (gl-kernel-lab/spark-rdma) on the "
            "import path"
        ) from exc
    return spark_rdma


def _take_ports(count: int) -> int:
    if not _next_port:
        _next_port.append(int(envs.SGLANG_H3_SPARK_COLLECTIVES_PORT))
    port = _next_port[0]
    _next_port[0] += count
    return port


def _setup(group: dist.ProcessGroup) -> tuple[tuple[int, ...], int]:
    """The group's global ranks (the cache key) after checking it can carry spark_rdma."""
    world = dist.get_world_size(group)
    if world not in _SUPPORTED_WORLDS:
        raise RuntimeError(
            f"SGLANG_H3_NCCL_FREE: spark_rdma serves 2, 4 or 8 ranks; a group has {world}"
        )
    if dist.get_backend(group) != "gloo":
        raise RuntimeError(
            "SGLANG_H3_NCCL_FREE: spark_rdma is set up on Gloo groups, got "
            f"{dist.get_backend(group)}"
        )
    return tuple(dist.get_process_group_ranks(group)), world


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.view(-1).view(torch.uint8)


def spark_all_to_all(
    group: dist.ProcessGroup, output: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    """torch.distributed.all_to_all_single(output, source) with equal splits, over
    the group's mesh for this size: source copied into its send region, the
    exchange, its receive region copied out; enqueued on the current stream."""
    if source.numel() != output.numel() or source.dtype != output.dtype:
        raise ValueError("spark_all_to_all needs equal-size operands of one dtype")
    if not (source.is_contiguous() and output.is_contiguous()):
        raise ValueError("spark_all_to_all takes contiguous tensors")
    world = dist.get_world_size(group)
    nbytes = source.numel() * source.element_size()
    if nbytes % world:
        raise ValueError(
            "spark_all_to_all needs a byte count divisible by the group size"
        )
    mesh = spark_mesh(group, nbytes // world)
    mesh.send().copy_(_bytes(source))
    mesh.exchange()
    _bytes(output).copy_(mesh.recv())
    return output


def spark_all_gather_into(
    group: dist.ProcessGroup, output: torch.Tensor, source: torch.Tensor
) -> torch.Tensor:
    """torch.distributed.all_gather_into_tensor(output, source) over the group's
    all-gather mesh for this size (copy in, exchange, copy out)."""
    world = dist.get_world_size(group)
    if output.numel() != world * source.numel() or source.dtype != output.dtype:
        raise ValueError("spark_all_gather_into needs output = world x source")
    if not (source.is_contiguous() and output.is_contiguous()):
        raise ValueError("spark_all_gather_into takes contiguous tensors")
    mesh = spark_mesh(group, source.numel() * source.element_size(), "all_gather")
    mesh.send().copy_(_bytes(source))
    mesh.exchange()
    _bytes(output).copy_(mesh.recv())
    return output


def spark_output_buffer(
    group: dist.ProcessGroup, shape: tuple[int, ...], dtype: torch.dtype
) -> torch.Tensor:
    """A contiguous tensor of `shape` and `dtype` at the start of the send
    region of the group's all-to-all mesh for that many bytes: a producer that
    writes its result here (the attention output) has it in place for
    spark_output_exchange, which then copies nothing."""
    world = dist.get_world_size(group)
    nbytes = math.prod(shape) * dtype.itemsize
    if nbytes % world:
        raise ValueError(
            "spark_output_buffer needs a byte count divisible by the group size"
        )
    return spark_mesh(group, nbytes // world).send().view(dtype).view(shape)


def spark_output_exchange(
    group: dist.ProcessGroup, x: torch.Tensor, order: tuple[int, ...]
) -> torch.Tensor:
    """The all-to-all of x.permute(order) along its first dimension (equal
    blocks, destination-major) over the group's mesh: the permuted tensor laid
    out in the send region, unless x already is there in that layout
    (spark_output_buffer), the exchange, and the receive region viewed with the
    permuted shape (block r is rank r's); enqueued on the current stream."""
    world = dist.get_world_size(group)
    nbytes = x.numel() * x.element_size()
    if nbytes % world:
        raise ValueError(
            "spark_output_exchange needs a byte count divisible by the group size"
        )
    mesh = spark_mesh(group, nbytes // world)
    shape = tuple(x.shape[i] for i in order)
    send = mesh.send().view(x.dtype).view(shape)
    source = x.permute(order)
    if x.data_ptr() == send.data_ptr():
        # Written in place by the producer: the permuted view must be the send
        # layout itself (a copy between overlapping layouts would corrupt it).
        if not source.is_contiguous():
            raise RuntimeError(
                "spark_output_exchange: x is in the send region but not in its layout"
            )
    else:
        send.copy_(source)
    mesh.exchange()
    return mesh.recv().view(x.dtype).view(shape)


def spark_mesh(group: dist.ProcessGroup, block: int, op: str = "all_to_all"):
    """The zero-copy MeshExchange of `block` bytes per peer over group's ranks;
    created on first use (collectively: every rank reaches it in the same order)."""
    ranks, world = _setup(group)
    key = (ranks, int(block), op)
    with _lock:
        mesh = _meshes.get(key)
        if mesh is None:
            library = _library()
            from spark_rdma.mesh import port_span

            mesh = library.MeshExchange(
                group,
                int(block),
                op=op,
                base_port=_take_ports(port_span(world)),
                progress_group=_MESH_PROGRESS_GROUP,
            )
            _meshes[key] = mesh
        return mesh


def small_all_gather_mesh(coordinator: GroupCoordinator, per_rank: int):
    """A dedicated float32 all-gather MeshExchange for host-visible control values
    (MiniMax-H3 Cache-DiT early decision on its side stream), sharing the meshes'
    progress group and isolated from main-stream spark_mesh keys."""
    if per_rank <= 0:
        raise ValueError(f"small_all_gather_mesh needs per_rank > 0, got {per_rank}")
    ranks, world = _setup(coordinator.cpu_group)
    nbytes = int(per_rank) * 4
    key = (ranks, nbytes, "all_gather_control")
    with _lock:
        mesh = _meshes.get(key)
        if mesh is None:
            library = _library()
            from spark_rdma.mesh import port_span

            mesh = library.MeshExchange(
                coordinator.cpu_group,
                nbytes,
                op="all_gather",
                base_port=_take_ports(port_span(world)),
                progress_group=_MESH_PROGRESS_GROUP,
            )
            _meshes[key] = mesh
        return mesh


class SparkUlyssesCollectives:
    """FlashInfer UlyssesCommunicator's device collectives over spark_rdma meshes
    (its UlyssesCollectives carrier): the Sage statistics gather and payload
    exchange move the same bytes NCCL would, between the same kernels."""

    def __init__(self, group: dist.ProcessGroup) -> None:
        self.ranks, self.world = _setup(group)
        self.group = group

    def exchange_buffers(self, shape, dtype, device):
        """FlashInfer's Sage2 payload buffers ([world, chunk] uint8): this group's
        mesh regions, so the payload is packed into and unpacked from registered
        memory and the exchange copies nothing."""
        world, block = shape
        if dtype != torch.uint8 or world != self.world:
            return None
        mesh = spark_mesh(self.group, block)
        return mesh.send().view(shape), mesh.recv().view(shape)

    def all_to_all_single(self, output: torch.Tensor, input: torch.Tensor) -> None:
        if input.dtype == torch.uint8 and input.numel() % self.world == 0:
            mesh = _meshes.get((self.ranks, input.numel() // self.world, "all_to_all"))
            if (
                mesh is not None
                and input.data_ptr() == mesh.send().data_ptr()
                and output.data_ptr() == mesh.recv().data_ptr()
                and output.numel() == input.numel()
            ):
                mesh.exchange()
                return
        spark_all_to_all(self.group, output, input)

    def all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor) -> None:
        spark_all_gather_into(self.group, output, input)


def _gather(coordinator: GroupCoordinator):
    ranks, world = _setup(coordinator.cpu_group)
    with _lock:
        gather = _gathers.get(ranks)
        if gather is None:
            library = _library()
            policy = library.GatherPolicy()
            gather = library.AllGather(
                coordinator.cpu_group,
                base_port=_take_ports(policy.port_span(world)),
                device=torch.cuda.current_device(),
                policy=policy,
            )
            _gathers[ranks] = gather
        return gather


def spark_all_gather(
    coordinator: GroupCoordinator,
    tensor: torch.Tensor,
    *,
    host_gate: bool = False,
    exact: bool = True,
) -> torch.Tensor:
    """AllGather along dim 0 over spark_rdma (torch.cat of every rank's tensor in
    rank order). host_gate: synchronize the current stream first, so a sliced
    gather's arrival waits do not hold up copies other streams queue behind them
    on GB10's shared hardware queues (the VAE decode). exact=False: slices only,
    without taking one of the gather's exact-size communicators (a probe)."""
    if coordinator.world_size == 1:
        return tensor
    return _gather(coordinator).all_gather(
        tensor, exact=exact, host_gate=host_gate
    )  # it refuses non-CUDA tensors


def check_transport() -> None:
    """Raise any spark_rdma transport error so far (waits for the queued work)."""
    with _lock:
        gathers = list(_gathers.values())
        meshes = list(_meshes.values())
    for gather in gathers:
        gather.check()
    torch.cuda.current_stream().synchronize()  # the meshes' exchanges so far
    for mesh in meshes:
        mesh.check()
    try:
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.gb10_head_pipeline import (
            check_active,
        )

        check_active()
    except ImportError:
        pass


# Start-up host memory. On GB10 the registered host memory spark_rdma uses must
# be placed before the work it serves, in clean memory: a segment the host pool
# adds later (when no free block fits) makes the kernel compact free memory at
# that moment, inside a request. So the pool is placed once at start-up, after
# the process groups and before any model is read, for one request at the
# declared maximum sequence (minimax_h3_ulysses_max_seq_len): every mesh and
# gather then takes its pieces from it.
_HOST_POOL_MARGIN = 0.10  # what the bounds below leave out, without a second placement
_STATS_BOUND_BYTES = (
    1 << 20
)  # the Sage statistics per rank (k sums, v maxima, boundary descriptors) stay well below
_ROW_ALIGN = 64  # the model pads the packed sequence to a multiple of 64 rows


def mesh_host_bytes(world: int, block: int) -> int:
    """Host-pool bytes one spark_rdma.MeshExchange of `block` bytes per peer
    takes on a rank: its send and receive regions and every peer transport's
    flag words."""
    from spark_rdma.host_pool import footprint
    from spark_rdma.transport import FLAG_SLOT_BYTES

    return 2 * footprint(world * block) + (world - 1) * footprint(FLAG_SLOT_BYTES)


def mesh_progress_host_bytes() -> int:
    """Host-pool bytes of the meshes' shared progress thread (_MESH_PROGRESS_GROUP):
    its doorbell, which every post writes and the idle thread waits on."""
    from spark_rdma.host_pool import footprint
    from spark_rdma.transport import DOORBELL_BYTES

    return footprint(DOORBELL_BYTES)


def startup_host_bytes(
    server_args, ulysses_world: int, gathers: list[tuple[tuple[int, ...], list]]
) -> int:
    """Host-pool bytes to place at start-up on this rank: one request at the
    declared maximum sequence -- the Ulysses QKV, output and statistics meshes
    of an attention layer (when Ulysses is on) and the AllGathers
    (gathers: (rank set, per-rank sizes) per group; groups over the same ranks
    share one AllGather) -- plus _HOST_POOL_MARGIN."""
    arch = server_args.pipeline_config.dit_config.arch_config
    need = 0
    if ulysses_world > 1:
        sequence = (
            -(-int(getattr(server_args, "minimax_h3_ulysses_max_seq_len", 131072)) // _ROW_ALIGN)
            * _ROW_ALIGN
        )
        rows = -(-sequence // ulysses_world)
        heads, head_dim = int(arch.num_attention_heads), int(arch.attention_head_dim)
        head_pipeline_bytes = None
        if ulysses_world in _SUPPORTED_WORLDS and heads % ulysses_world == 0 and head_dim == 128:
            try:
                from spark_rdma import SlottedMesh  # noqa: F401
                from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.gb10_head_pipeline import (
                    pinned_bytes,
                )
                from sglang.multimodal_gen.runtime.models.dits.minimax_h3_row_partition import (
                    capacity_for,
                )

                cap_rows = capacity_for(sequence, ulysses_world)
                head_pipeline_bytes = pinned_bytes(
                    ulysses_world, (cap_rows, heads, head_dim)
                )
            except ImportError:
                head_pipeline_bytes = None
        if head_pipeline_bytes is not None:
            need += head_pipeline_bytes
        else:
            from flashinfer.comm._ulysses_lowp import payload_spec

            chunk = int(
                payload_spec(
                    batch_size=1,
                    local_sequence=rows,
                    num_heads=heads,
                    head_dim=head_dim,
                    world_size=ulysses_world,
                )["chunk_bytes"]
            )
            need += mesh_host_bytes(ulysses_world, chunk)  # Sage QKV payload
            need += mesh_host_bytes(
                ulysses_world, rows * heads * head_dim * 2 // ulysses_world
            )  # bf16 output
            need += mesh_host_bytes(ulysses_world, _STATS_BOUND_BYTES)  # statistics gather
            need += mesh_progress_host_bytes()  # the meshes' one progress thread
    by_ranks: dict[tuple[int, ...], list] = {}
    for ranks, sizes in gathers:
        if len(ranks) > 1:
            by_ranks.setdefault(tuple(ranks), []).extend(sizes)
    library = _library()
    for (
        ranks,
        sizes,
    ) in by_ranks.items():  # one AllGather per rank set (_gather), as configured there
        need += library.host_need(len(ranks), sizes, policy=library.GatherPolicy())
    return int(need * (1 + _HOST_POOL_MARGIN))


def reserve_host_memory(server_args, sp, decode) -> int:
    """Place the start-up host memory (startup_host_bytes) in the spark_rdma
    host pool, for the SP group (logits gather and the Ulysses meshes) and the
    decode group (VAE tile gathers, sizes known only later); returns the bytes
    asked for."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_ulysses_parallel_world_size,
    )

    arch = server_args.pipeline_config.dit_config.arch_config
    columns = int(arch.latents_dim) * math.prod(arch.patch_size) + int(
        arch.audio_latents_dim
    )
    sequence = (
        -(-int(getattr(server_args, "minimax_h3_ulysses_max_seq_len", 131072)) // _ROW_ALIGN) * _ROW_ALIGN
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_row_partition import (
        capacity_for,
    )

    sp_world = max(sp.world_size, 1)
    logits_rows = (
        capacity_for(sequence, sp_world)
        if sp_world in _SUPPORTED_WORLDS
        else -(-sequence // sp_world)
    )
    logits = logits_rows * columns * 4  # fp32 rows of this rank
    need = startup_host_bytes(
        server_args,
        get_ulysses_parallel_world_size(),
        [(tuple(sp.ranks), [logits]), (tuple(decode.ranks), [None])],
    )
    from spark_rdma import host_pool

    host_pool.ensure(need, "MiniMax-H3 NCCL-free start-up (declared maximum sequence)")
    return need


def preflight(coordinator: GroupCoordinator) -> None:
    """Connect the group's spark_rdma AllGather and check one gather.

    Every rank of the group calls this at startup; any rank's failure raises on
    every rank (the setup exchanges errors over Gloo), so the server stops
    instead of serving without its transport.
    """
    if coordinator.world_size == 1:
        return
    probe = torch.full(
        (64,), float(coordinator.rank_in_group), device=coordinator.device
    )
    gathered = spark_all_gather(coordinator, probe, exact=False)
    _gather(coordinator).check()
    expected = torch.arange(
        coordinator.world_size, device=coordinator.device, dtype=probe.dtype
    ).repeat_interleave(64)
    if not torch.equal(gathered, expected):
        raise RuntimeError(
            f"SGLANG_H3_NCCL_FREE: spark_rdma AllGather check failed on group "
            f"{coordinator.unique_name}"
        )
