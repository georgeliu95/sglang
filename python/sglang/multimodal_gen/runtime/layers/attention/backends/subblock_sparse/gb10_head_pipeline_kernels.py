# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for GB10 BF16 head-group RDMA overlap over FlashInfer Sage2 wire bytes.

- ``CakeOperands`` unpacks received Sage2 wire bytes straight into CAKE attention
  operands in one pass, reading this rank's own row from its send region and peer
  rows from the receive region without staging copies.
- ``_scatter_bf16_output`` scatters a 1-head BF16 attention band directly into
  this rank's output columns and each peer's host-pinned send slot.
- ``PeerRows`` places every peer's received BF16 rows of the final band into
  output columns in one SM kernel right before ``out_proj``.
"""

from __future__ import annotations

import msgspec
import torch
import triton
import triton.language as tl

from sglang.multimodal_gen.runtime.models.dits.minimax_h3_row_partition import (
    RowPartition,
)

Q_GROUP = 32
K_GROUP = 64
DIM = 128
V_SCALE_MAX = 2.25


class AlignedV2GStats(msgspec.Struct):
    """Per-call Sage2 statistics bundle for 64-aligned (uniform or uneven) shards."""

    k_mean_global: torch.Tensor
    v_scale_global: torch.Tensor
    q_amax_final: torch.Tensor
    k_amax_final: torch.Tensor


def _slots(local_sequence: int, group: int) -> int:
    return (local_sequence + 2 * group - 2) // group


def _chunk_bytes(local_sequence: int, count: int, dim: int = DIM) -> int:
    widths = (dim, dim, dim, _slots(local_sequence, Q_GROUP) * 4, _slots(local_sequence, K_GROUP) * 4)
    lengths = (local_sequence, local_sequence, local_sequence, 1, 1)
    raw = sum(n * count * w for n, w in zip(lengths, widths, strict=True))
    return -(-raw // 128) * 128


class CakeOperands:
    """Persistent CAKE operands for one head band (reused across calls under stream order)."""

    def __init__(
        self,
        world: int,
        shard: int | RowPartition,
        count: int,
        used: int,
        device: torch.device,
    ) -> None:
        self.world = world
        self.count = count
        self.used = used
        self.device = device
        self.vs = triton.cdiv(used, 64) * 64
        self.qg = triton.cdiv(used, 128) * 4
        self.kg = triton.cdiv(used, 64)
        self.q = torch.empty((1, count, used, DIM), dtype=torch.int8, device=device)
        self.k = torch.empty_like(self.q)
        self.v = torch.empty(
            (1, count, DIM, self.vs), dtype=torch.float8_e4m3fn, device=device
        )
        self.q_scale = torch.empty(
            (1, count, self.qg), dtype=torch.float32, device=device
        )
        self.k_scale = torch.empty(
            (1, count, self.kg), dtype=torch.float32, device=device
        )
        if isinstance(shard, RowPartition):
            self.set_partition(shard)
        else:
            self.set_uniform_shard(int(shard))

    def set_uniform_shard(self, shard: int) -> None:
        """Bind an equal-shard layout (supports non-64-aligned shards when partition is None)."""
        self.partition = None
        self.shard = shard
        self.logical = self.world * shard
        self._max_rows = shard
        self.main = shard * self.count * DIM
        self.q_slots = _slots(shard, Q_GROUP)
        self.k_slots = _slots(shard, K_GROUP)
        self.q_scale_offset = 3 * self.main
        self.k_scale_offset = self.q_scale_offset + self.count * self.q_slots * 4
        offsets = tuple(r * shard for r in range(self.world + 1))
        padded = offsets + (self.logical,) * (8 - self.world)
        self._bounds = padded[1:8]
        self._offsets_dev = torch.tensor(padded, dtype=torch.int32, device=self.device)

    def set_partition(self, partition: RowPartition) -> None:
        """Bind a new RowPartition without reallocating operand buffers."""
        if partition.world != self.world:
            raise ValueError(f"RowPartition world {partition.world} != {self.world}")
        self.partition = partition
        self.shard = partition.capacity
        self.logical = partition.total
        self._max_rows = max(partition.counts)
        self.main = partition.capacity * self.count * DIM
        self.q_slots = _slots(partition.capacity, Q_GROUP)
        self.k_slots = _slots(partition.capacity, K_GROUP)
        self.q_scale_offset = 3 * self.main
        self.k_scale_offset = self.q_scale_offset + self.count * self.q_slots * 4
        padded = partition.padded_offsets(8)
        self._bounds = padded[1:8]
        self._offsets_dev = torch.tensor(padded, dtype=torch.int32, device=self.device)

    def fill(
        self, wire: torch.Tensor, own: torch.Tensor | None = None, rank: int = 0
    ) -> tuple[torch.Tensor, ...]:
        chunk = wire.shape[1]
        min_chunk = _chunk_bytes(self._max_rows, self.count, DIM)
        if wire.shape[0] != self.world or chunk < min_chunk:
            raise ValueError("wire chunk does not match this band's Sage payload layout")
        delta = 0
        if own is not None:
            if (
                own.shape != wire.shape
                or own.dtype != wire.dtype
                or not own.is_contiguous()
                or not 0 <= rank < self.world
            ):
                raise ValueError(
                    "own must be a contiguous tensor shaped like wire with rank in [0, world)"
                )
            delta = own.data_ptr() - wire.data_ptr()
            if delta % 4:
                raise ValueError(
                    "own and wire must be 4-byte aligned relative to each other"
                )
        o1, o2, o3, o4, o5, o6, o7 = self._bounds
        tile = 64
        _wire_to_cake[(triton.cdiv(self.vs, tile), self.count)](
            wire,
            self.q.view(torch.uint8),
            self.k.view(torch.uint8),
            self.v.view(torch.uint8),
            self._offsets_dev,
            chunk,
            self.used,
            self.logical,
            self.vs,
            self.count,
            self.world,
            o1,
            o2,
            o3,
            o4,
            o5,
            o6,
            o7,
            delta,
            rank,
            DIM=DIM,
            TILE=tile,
            OWN_ROW=own is not None,
        )
        block = 1024
        _wire_scales[(triton.cdiv(max(self.qg, self.kg), block), self.count)](
            wire.view(torch.int32),
            self.q_scale.view(torch.int32),
            self.k_scale.view(torch.int32),
            self._offsets_dev,
            chunk // 4,
            self.logical,
            self.count,
            self.world,
            o1,
            o2,
            o3,
            o4,
            o5,
            o6,
            o7,
            self.qg,
            self.kg,
            delta // 4,
            rank,
            DIM=DIM,
            QGROUP=Q_GROUP,
            KGROUP=K_GROUP,
            BLOCK=block,
            OWN_ROW=own is not None,
        )
        return self.q, self.k, self.v, self.q_scale, self.k_scale


@triton.jit
def _wire_to_cake(
    W,
    CQ,
    CK,
    CV,
    OFF,
    chunk,
    used,
    logical,
    VS,
    count,
    world,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    DELTA,
    RANK,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    OWN_ROW: tl.constexpr,
):
    h = tl.program_id(1)
    t = tl.program_id(0) * TILE + tl.arange(0, TILE)
    d = tl.arange(0, DIM)
    source = (
        (t >= o1).to(tl.int32)
        + (t >= o2).to(tl.int32)
        + (t >= o3).to(tl.int32)
        + (t >= o4).to(tl.int32)
        + (t >= o5).to(tl.int32)
        + (t >= o6).to(tl.int32)
        + (t >= o7).to(tl.int32)
    )
    source = tl.minimum(source, world - 1)
    src_start = tl.load(OFF + source)
    src_rows = tl.load(OFF + source + 1) - src_start
    src_main = src_rows.to(tl.int64) * count * DIM
    row = (
        source.to(tl.int64) * chunk
        + ((t - src_start).to(tl.int64) * count + h) * DIM
    )
    if OWN_ROW:
        row += tl.where(source == RANK, DELTA.to(tl.int64), 0)
    live = (t < used)[:, None]
    q = tl.load(W + row[:, None] + d[None, :], mask=live, other=0)
    k = tl.load(W + (row + src_main)[:, None] + d[None, :], mask=live, other=0)
    out = (h * used + t).to(tl.int64) * DIM
    tl.store(CQ + out[:, None] + d[None, :], q, mask=live)
    tl.store(CK + out[:, None] + d[None, :], k, mask=live)
    # Inverse of FlashInfer's 16-token V permutation for CAKE [h, D, VS].
    p = t % 16
    token = t - p + ((p >> 1) & 1) * 8 + (p >> 2) * 2 + (p & 1)
    vsource = (
        (token >= o1).to(tl.int32)
        + (token >= o2).to(tl.int32)
        + (token >= o3).to(tl.int32)
        + (token >= o4).to(tl.int32)
        + (token >= o5).to(tl.int32)
        + (token >= o6).to(tl.int32)
        + (token >= o7).to(tl.int32)
    )
    vsource = tl.minimum(vsource, world - 1)
    vstart = tl.load(OFF + vsource)
    vrows = tl.load(OFF + vsource + 1) - vstart
    vmain = vrows.to(tl.int64) * count * DIM
    vrow = (
        vsource.to(tl.int64) * chunk
        + 2 * vmain
        + ((token - vstart).to(tl.int64) * count + h) * DIM
    )
    if OWN_ROW:
        vrow += tl.where(vsource == RANK, DELTA.to(tl.int64), 0)
    v = tl.load(
        W + vrow[:, None] + d[None, :],
        mask=((token < logical) & (t < VS))[:, None],
        other=0,
    )
    column = (h * DIM + d).to(tl.int64) * VS
    tl.store(CV + column[:, None] + t[None, :], tl.trans(v), mask=(t < VS)[None, :])


@triton.jit
def _wire_scales(
    W,
    CQS,
    CKS,
    OFF,
    chunk,
    logical,
    count,
    world,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    QG,
    KG,
    DELTA,
    RANK,
    DIM: tl.constexpr,
    QGROUP: tl.constexpr,
    KGROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    OWN_ROW: tl.constexpr,
):
    h = tl.program_id(1)
    g = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    qt = g * QGROUP
    q_owner = (
        (qt >= o1).to(tl.int32)
        + (qt >= o2).to(tl.int32)
        + (qt >= o3).to(tl.int32)
        + (qt >= o4).to(tl.int32)
        + (qt >= o5).to(tl.int32)
        + (qt >= o6).to(tl.int32)
        + (qt >= o7).to(tl.int32)
    )
    q_owner = tl.minimum(q_owner, world - 1)
    q_start = tl.load(OFF + q_owner)
    q_rows = tl.load(OFF + q_owner + 1) - q_start
    q_main_words = (q_rows.to(tl.int64) * count * DIM) // 4
    q_offset = 3 * q_main_words
    q_slots = (q_rows + 2 * QGROUP - 2) // QGROUP
    slot = g - q_start // QGROUP
    live = g < (logical + QGROUP - 1) // QGROUP
    base = q_owner.to(tl.int64) * chunk
    if OWN_ROW:
        base += tl.where(q_owner == RANK, DELTA.to(tl.int64), 0)
    value = tl.load(
        W + base + q_offset + h * q_slots + slot, mask=live & (g < QG), other=0
    )
    tl.store(CQS + h * QG + g, value, mask=g < QG)

    kt = g * KGROUP
    k_owner = (
        (kt >= o1).to(tl.int32)
        + (kt >= o2).to(tl.int32)
        + (kt >= o3).to(tl.int32)
        + (kt >= o4).to(tl.int32)
        + (kt >= o5).to(tl.int32)
        + (kt >= o6).to(tl.int32)
        + (kt >= o7).to(tl.int32)
    )
    k_owner = tl.minimum(k_owner, world - 1)
    k_start = tl.load(OFF + k_owner)
    k_rows = tl.load(OFF + k_owner + 1) - k_start
    k_main_words = (k_rows.to(tl.int64) * count * DIM) // 4
    k_q_slots = (k_rows + 2 * QGROUP - 2) // QGROUP
    k_offset = 3 * k_main_words + count * k_q_slots
    k_slots = (k_rows + 2 * KGROUP - 2) // KGROUP
    slot = g - k_start // KGROUP
    live = g < (logical + KGROUP - 1) // KGROUP
    base = k_owner.to(tl.int64) * chunk
    if OWN_ROW:
        base += tl.where(k_owner == RANK, DELTA.to(tl.int64), 0)
    value = tl.load(
        W + base + k_offset + h * k_slots + slot, mask=live & (g < KG), other=0
    )
    tl.store(CKS + h * KG + g, value, mask=g < KG)


@triton.jit
def _scatter_bf16_output(
    src,
    own_dst,
    send_band,
    OFF,
    slot_words,
    own_pitch,
    own_col,
    own,
    used,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    owner = tl.program_id(1)
    owner_start = tl.load(OFF + owner)
    owner_rows = tl.load(OFF + owner + 1) - owner_start
    words = tl.arange(0, WIDTH)
    in_shard = rows < owner_rows
    t = owner_start.to(tl.int64) + rows.to(tl.int64)
    in_used = in_shard & (t < used)
    x = tl.load(
        src + (t * WIDTH)[:, None] + words[None, :], mask=in_used[:, None], other=0
    )
    if owner == own:
        tl.store(
            own_dst + (rows.to(tl.int64) * own_pitch + own_col)[:, None] + words[None, :],
            x,
            mask=in_shard[:, None],
        )
    else:
        tl.store(
            send_band
            + owner.to(tl.int64) * slot_words
            + (rows.to(tl.int64) * WIDTH)[:, None]
            + words[None, :],
            x,
            mask=in_shard[:, None],
        )


def scatter_bf16_output(
    attn: torch.Tensor,
    output_i32: torch.Tensor,
    send_band_i32: torch.Tensor,
    *,
    offsets: torch.Tensor,
    max_rows: int,
    own_col: int,
    own_rank: int,
    used: int,
    width_words: int,
) -> None:
    _scatter_bf16_output[(triton.cdiv(max_rows, 64), send_band_i32.shape[0])](
        attn.view(torch.int32).view(used, width_words),
        output_i32,
        send_band_i32,
        offsets,
        send_band_i32.shape[1],
        output_i32.shape[1],
        own_col,
        own_rank,
        used,
        WIDTH=width_words,
        BLOCK_ROWS=64,
    )


@triton.jit
def _place_peer_rows(
    src,
    src_peer,
    dst,
    dst_pitch,
    dst_col,
    dst_peer,
    skip,
    shard,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    peer = tl.program_id(1)
    words = tl.arange(0, WIDTH)
    live = ((rows < shard) & (peer != skip))[:, None]
    x = tl.load(
        src + peer.to(tl.int64) * src_peer + (rows.to(tl.int64) * WIDTH)[:, None] + words[None, :],
        mask=live,
    )
    tl.store(
        dst
        + (rows.to(tl.int64) * dst_pitch + dst_col + peer * dst_peer)[:, None]
        + words[None, :],
        x,
        mask=live,
    )


class PeerRows:
    """Place every peer's received int32 rows of one band into output columns in one SM kernel."""

    BLOCK_ROWS = 64

    def __init__(
        self,
        band: torch.Tensor,
        operand: torch.Tensor,
        shard: int,
        width: int,
        first_col: int,
        peer_cols: int,
        own: int,
    ) -> None:
        if (
            band.dtype != torch.int32
            or operand.dtype != torch.int32
            or not band.is_contiguous()
            or not operand.is_contiguous()
        ):
            raise ValueError("peer rows move contiguous int32 words")
        world = band.shape[0]
        if (
            width <= 0
            or width & (width - 1)
            or shard * width > band.shape[1]
            or shard > operand.shape[0]
            or first_col + (world - 1) * peer_cols + width > operand.shape[1]
        ):
            raise ValueError("peer rows run outside their slot or the operand")
        self.band = band
        self.operand = operand
        self.args = (band.shape[1], operand.shape[1], first_col, peer_cols, own, shard)
        self.width = width
        self.grid = (triton.cdiv(shard, self.BLOCK_ROWS), world)

    def submit(self) -> None:
        src_peer, pitch, first_col, peer_cols, own, shard = self.args
        _place_peer_rows[self.grid](
            self.band,
            src_peer,
            self.operand,
            pitch,
            first_col,
            peer_cols,
            own,
            shard,
            WIDTH=self.width,
            BLOCK_ROWS=self.BLOCK_ROWS,
        )


@triton.jit
def _quant_int8_group_pack_kernel(
    inp_ptr,
    mean_ptr,
    amax_ptr,
    out_ptr,
    local_seq,
    local_heads,
    slot_stride_bytes,
    section_offset_bytes,
    scale_offset_bytes,
    slots_alloc,
    stride_tok,
    stride_head,
    GROUP: tl.constexpr,
    SUB_MEAN: tl.constexpr,
    DIM_C: tl.constexpr,
):
    slot = tl.program_id(0)
    head_id = tl.program_id(1)
    dest = head_id // local_heads
    local_head = head_id % local_heads

    amax = tl.load(amax_ptr + head_id * slots_alloc + slot).to(tl.float32)
    # Match FlashInfer's --use_fast_math (div.approx.f32) bit-for-bit on amax/127 and 127/amax.
    c127 = tl.full([], 127.0, dtype=tl.float32)
    scale_out = tl.inline_asm_elementwise(
        asm="div.approx.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[amax, c127],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    inv = tl.inline_asm_elementwise(
        asm="div.approx.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[c127, amax],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )

    scale_byte = (
        dest.to(tl.int64) * slot_stride_bytes
        + scale_offset_bytes
        + (local_head * slots_alloc + slot) * 4
    )
    tl.store((out_ptr + scale_byte).to(tl.pointer_type(tl.float32)), scale_out)

    d = tl.arange(0, DIM_C)
    if SUB_MEAN:
        mean_vec = tl.load(mean_ptr + head_id * DIM_C + d).to(tl.float32)

    tok = slot * GROUP + tl.arange(0, GROUP)
    live = tok < local_seq
    in_offs = tok.to(tl.int64)[:, None] * stride_tok + head_id * stride_head + d[None, :]
    x = tl.load(inp_ptr + in_offs, mask=live[:, None], other=0.0).to(tl.float32)
    if SUB_MEAN:
        x = x - mean_vec[None, :]

    q_i8 = tl.inline_asm_elementwise(
        asm="cvt.rni.sat.s8.f32 $0, $1;",
        constraints="=r,f",
        args=[x * inv],
        dtype=tl.int8,
        is_pure=True,
        pack=1,
    )
    out_base = dest.to(tl.int64) * slot_stride_bytes + section_offset_bytes
    out_offs = (tok.to(tl.int64) * local_heads + local_head)[:, None] * DIM_C + d[None, :]
    tl.store(
        (out_ptr + out_base + out_offs).to(tl.pointer_type(tl.int8)),
        q_i8,
        mask=live[:, None],
    )


@triton.jit
def _quant_v_fp8_pack_kernel(
    inp_ptr,
    scale_ptr,
    out_ptr,
    local_seq,
    local_heads,
    slot_stride_bytes,
    v_offset_bytes,
    stride_tok,
    stride_head,
    IS_BF16: tl.constexpr,
    TILE: tl.constexpr,
    DIM_C: tl.constexpr,
):
    tile_id = tl.program_id(0)
    head_id = tl.program_id(1)
    dest = head_id // local_heads
    local_head = head_id % local_heads

    d = tl.arange(0, DIM_C)
    scale_val = tl.load(scale_ptr + head_id * DIM_C + d).to(tl.float32)
    prod = scale_val * 2.25
    amax_val = prod.to(tl.bfloat16).to(tl.float32) if IS_BF16 else prod.to(tl.float16).to(tl.float32)
    num = tl.full([DIM_C], 2.25, dtype=tl.float32)
    safe_den = tl.where(amax_val == 0.0, 1.0, amax_val)
    approx_inv = tl.inline_asm_elementwise(
        asm="div.approx.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[num, safe_den],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    inv = tl.where(amax_val == 0.0, 0.0, approx_inv)

    tok = tile_id * TILE + tl.arange(0, TILE)
    live = tok < local_seq
    in_offs = tok.to(tl.int64)[:, None] * stride_tok + head_id * stride_head + d[None, :]
    x = tl.load(inp_ptr + in_offs, mask=live[:, None], other=0.0).to(tl.float32)
    v_fp8 = (x * inv[None, :]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)

    out_base = dest.to(tl.int64) * slot_stride_bytes + v_offset_bytes
    out_offs = (tok.to(tl.int64) * local_heads + local_head)[:, None] * DIM_C + d[None, :]
    tl.store(out_ptr + out_base + out_offs, v_fp8, mask=live[:, None])


def quant_q_pack_strided(
    q: torch.Tensor,
    q_amax: torch.Tensor,
    out: torch.Tensor,
    world: int,
) -> None:
    """Quantize Q [1, n_r, H, 128] into strided uint8 [world, slot_stride_bytes]."""
    batch, local_seq, num_heads, dim = q.shape
    if batch != 1 or dim != DIM or num_heads % world != 0 or local_seq % K_GROUP != 0:
        raise ValueError(f"quant_q_pack_strided: invalid q shape {tuple(q.shape)} for world={world}")
    local_heads = num_heads // world
    chunk = _chunk_bytes(local_seq, local_heads, dim)
    if out.ndim != 2 or out.shape[0] != world or out.shape[1] < chunk or not out.is_contiguous():
        raise ValueError(f"out must be contiguous uint8 [{world}, >= {chunk}], got {tuple(out.shape)}")
    main = local_seq * local_heads * dim
    q_slots = _slots(local_seq, Q_GROUP)
    q_scale_off = 3 * main
    out[:, q_scale_off:chunk].zero_()
    _quant_int8_group_pack_kernel[(local_seq // Q_GROUP, num_heads)](
        q,
        q,
        q_amax.contiguous(),
        out,
        local_seq,
        local_heads,
        out.shape[1],
        0,
        q_scale_off,
        q_slots,
        q.stride(1),
        q.stride(2),
        GROUP=Q_GROUP,
        SUB_MEAN=False,
        DIM_C=DIM,
    )


def quant_kv_pack_strided(
    k: torch.Tensor,
    v: torch.Tensor,
    k_mean: torch.Tensor,
    k_amax: torch.Tensor,
    v_scale: torch.Tensor,
    out: torch.Tensor,
    world: int,
) -> None:
    """Quantize K/V [1, n_r, H, 128] into strided uint8 [world, slot_stride_bytes]."""
    batch, local_seq, num_heads, dim = k.shape
    if batch != 1 or dim != DIM or num_heads % world != 0 or local_seq % K_GROUP != 0:
        raise ValueError(f"quant_kv_pack_strided: invalid k shape {tuple(k.shape)} for world={world}")
    local_heads = num_heads // world
    chunk = _chunk_bytes(local_seq, local_heads, dim)
    if out.ndim != 2 or out.shape[0] != world or out.shape[1] < chunk or not out.is_contiguous():
        raise ValueError(f"out must be contiguous uint8 [{world}, >= {chunk}], got {tuple(out.shape)}")
    main = local_seq * local_heads * dim
    q_slots = _slots(local_seq, Q_GROUP)
    k_slots = _slots(local_seq, K_GROUP)
    k_scale_off = 3 * main + local_heads * q_slots * 4
    _quant_int8_group_pack_kernel[(local_seq // K_GROUP, num_heads)](
        k,
        k_mean.contiguous(),
        k_amax.contiguous(),
        out,
        local_seq,
        local_heads,
        out.shape[1],
        main,
        k_scale_off,
        k_slots,
        k.stride(1),
        k.stride(2),
        GROUP=K_GROUP,
        SUB_MEAN=True,
        DIM_C=DIM,
    )
    tile = 32
    _quant_v_fp8_pack_kernel[(triton.cdiv(local_seq, tile), num_heads)](
        v,
        v_scale.contiguous(),
        out,
        local_seq,
        local_heads,
        out.shape[1],
        2 * main,
        v.stride(1),
        v.stride(2),
        IS_BF16=(v.dtype == torch.bfloat16),
        TILE=tile,
        DIM_C=DIM,
    )


def quant_and_pack_strided(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    stats: AlignedV2GStats,
    out: torch.Tensor,
    world: int,
) -> None:
    quant_q_pack_strided(q, stats.q_amax_final, out, world)
    quant_kv_pack_strided(
        k, v, stats.k_mean_global, stats.k_amax_final, stats.v_scale_global, out, world
    )


def local_aligned_stats(
    q4: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    lowp_mod,
    send_buf: torch.Tensor,
) -> torch.Tensor:
    """Compute local k_sum, v_amax, and 32-row q_amax using FlashInfer fused CUDA kernels."""
    module = lowp_mod.get_ulysses_lowp_module()
    pdl = lowp_mod._resolve_pdl(None, k4)
    k_sum, v_amax = lowp_mod._k_sum_v_amax_impl(k4, v4, None, pdl, module, zero_init=False)
    # 64-aligned shards have no cross-rank group boundaries; rank=0, world_size=2 satisfies V2-G check_v2g_rank.
    q_amax = lowp_mod._q_grouped_amax_impl(q4, 0, 2, lowp_mod.Q_GROUP, pdl, module)
    n_stat = k_sum.numel()
    send_buf[:n_stat].copy_(k_sum.reshape(-1))
    send_buf[n_stat : 2 * n_stat].copy_(v_amax.reshape(-1))
    return q_amax


def finalize_aligned_stats(
    gathered: torch.Tensor,
    q_amax: torch.Tensor,
    k4: torch.Tensor,
    lowp_mod,
    *,
    world: int,
    used: int,
    local_used: int,
) -> AlignedV2GStats:
    """Finalize global Sage2 stats for 64-aligned (uniform or uneven) shards via FlashInfer CUDA kernels."""
    batch, local_seq, heads, dim = k4.shape
    n_stat = heads * dim
    g = gathered.reshape(world, -1)
    stat_shape = (batch, heads, dim)
    k_mean_global = (
        (g[:, :n_stat].sum(dim=0).view(stat_shape) / float(used))
        .to(k4.dtype)
        .contiguous()
    )
    v_scale_global = (
        g[:, n_stat : 2 * n_stat].amax(dim=0).view(stat_shape) / V_SCALE_MAX
    ).contiguous()
    module = lowp_mod.get_ulysses_lowp_module()
    pdl = lowp_mod._resolve_pdl(None, k4)
    k_amax_final = lowp_mod._k_grouped_amax_impl(
        k4, k_mean_global, 0, 2, local_used, lowp_mod.K_GROUP, pdl, module
    )
    return AlignedV2GStats(
        k_mean_global=k_mean_global,
        v_scale_global=v_scale_global,
        q_amax_final=q_amax,
        k_amax_final=k_amax_final,
    )
