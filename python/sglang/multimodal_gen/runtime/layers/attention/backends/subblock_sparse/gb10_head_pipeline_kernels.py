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

import torch
import triton
import triton.language as tl

Q_GROUP = 32
K_GROUP = 64
DIM = 128


def _slots(local_sequence: int, group: int) -> int:
    return (local_sequence + 2 * group - 2) // group


class CakeOperands:
    """Persistent CAKE operands for one head band (reused across calls under stream order)."""

    def __init__(
        self, world: int, shard: int, count: int, used: int, device: torch.device
    ) -> None:
        self.world = world
        self.shard = shard
        self.count = count
        self.used = used
        self.vs = triton.cdiv(used, 64) * 64
        self.qg = triton.cdiv(used, 128) * 4
        self.kg = triton.cdiv(used, 64)
        self.main = shard * count * DIM
        self.q_slots = _slots(shard, Q_GROUP)
        self.k_slots = _slots(shard, K_GROUP)
        self.q_scale_offset = 3 * self.main
        self.k_scale_offset = self.q_scale_offset + count * self.q_slots * 4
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

    def fill(
        self, wire: torch.Tensor, own: torch.Tensor | None = None, rank: int = 0
    ) -> tuple[torch.Tensor, ...]:
        chunk = wire.shape[1]
        if (
            wire.shape[0] != self.world
            or chunk < self.k_scale_offset + self.count * self.k_slots * 4
        ):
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
        logical = self.world * self.shard
        tile = 64
        _wire_to_cake[(triton.cdiv(self.vs, tile), self.count)](
            wire,
            self.q.view(torch.uint8),
            self.k.view(torch.uint8),
            self.v.view(torch.uint8),
            chunk,
            self.main,
            self.shard,
            self.used,
            logical,
            self.vs,
            self.count,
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
            chunk // 4,
            self.q_scale_offset // 4,
            self.k_scale_offset // 4,
            self.shard,
            logical,
            self.q_slots,
            self.k_slots,
            self.qg,
            self.kg,
            delta // 4,
            rank,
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
    chunk,
    main,
    shard,
    used,
    logical,
    VS,
    count,
    DELTA,
    RANK,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    OWN_ROW: tl.constexpr,
):
    h = tl.program_id(1)
    t = tl.program_id(0) * TILE + tl.arange(0, TILE)
    d = tl.arange(0, DIM)
    source = t // shard
    row = (
        source.to(tl.int64) * chunk
        + ((t - source * shard).to(tl.int64) * count + h) * DIM
    )
    if OWN_ROW:
        row += tl.where(source == RANK, DELTA.to(tl.int64), 0)
    live = (t < used)[:, None]
    q = tl.load(W + row[:, None] + d[None, :], mask=live, other=0)
    k = tl.load(W + main + row[:, None] + d[None, :], mask=live, other=0)
    out = (h * used + t).to(tl.int64) * DIM
    tl.store(CQ + out[:, None] + d[None, :], q, mask=live)
    tl.store(CK + out[:, None] + d[None, :], k, mask=live)
    # Inverse of FlashInfer's 16-token V permutation for CAKE [h, D, VS].
    p = t % 16
    token = t - p + ((p >> 1) & 1) * 8 + (p >> 2) * 2 + (p & 1)
    vsource = token // shard
    vrow = (
        vsource.to(tl.int64) * chunk
        + 2 * main
        + ((token - vsource * shard).to(tl.int64) * count + h) * DIM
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
    chunk,
    q_offset,
    k_offset,
    shard,
    logical,
    q_slots,
    k_slots,
    QG,
    KG,
    DELTA,
    RANK,
    QGROUP: tl.constexpr,
    KGROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    OWN_ROW: tl.constexpr,
):
    h = tl.program_id(1)
    g = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    owner = g * QGROUP // shard
    slot = g - owner * shard // QGROUP
    live = g < (logical + QGROUP - 1) // QGROUP
    base = owner.to(tl.int64) * chunk
    if OWN_ROW:
        base += tl.where(owner == RANK, DELTA.to(tl.int64), 0)
    value = tl.load(
        W + base + q_offset + h * q_slots + slot, mask=live & (g < QG), other=0
    )
    tl.store(CQS + h * QG + g, value, mask=g < QG)
    owner = g * KGROUP // shard
    slot = g - owner * shard // KGROUP
    live = g < (logical + KGROUP - 1) // KGROUP
    base = owner.to(tl.int64) * chunk
    if OWN_ROW:
        base += tl.where(owner == RANK, DELTA.to(tl.int64), 0)
    value = tl.load(
        W + base + k_offset + h * k_slots + slot, mask=live & (g < KG), other=0
    )
    tl.store(CKS + h * KG + g, value, mask=g < KG)


@triton.jit
def _scatter_bf16_output(
    src,
    own_dst,
    send_band,
    slot_words,
    own_pitch,
    own_col,
    own,
    shard,
    used,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    owner = tl.program_id(1)
    words = tl.arange(0, WIDTH)
    in_shard = rows < shard
    t = owner.to(tl.int64) * shard + rows.to(tl.int64)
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
    own_col: int,
    own_rank: int,
    shard: int,
    used: int,
    width_words: int,
) -> None:
    _scatter_bf16_output[(triton.cdiv(shard, 64), send_band_i32.shape[0])](
        attn.view(torch.int32).view(used, width_words),
        output_i32,
        send_band_i32,
        send_band_i32.shape[1],
        output_i32.shape[1],
        own_col,
        own_rank,
        shard,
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
