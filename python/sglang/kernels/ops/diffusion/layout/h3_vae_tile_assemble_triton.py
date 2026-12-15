# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 VAE tile assembly in one pass, bit-identical to the eager chain.

The released decoder blends each tile with the one above, then with the one to
its left, crops it and copies it into the canvas: about eight small launches a
tile. Per output pixel that chain is

    v   = tile            or  fl(fl(up * a_y) + fl(tile * b_y))    top overlap
    out = v               or  fl(fl(left * a_x) + fl(v * b_x))     left overlap

with ``up`` / ``left`` the neighbours as decoded (not their blended versions)
and the ramp weights of ``blend``. Products and sums stay separate FP32
operations (``enable_fp_fusion=False``), as aten rounds them.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import mul_rn_f32

_BLOCK = 1024


@triton.jit
def _tile_assemble_kernel(
    out_ptr,
    tiles_ptr,
    tile_index_ptr,
    y_index_ptr,
    x_index_ptr,
    y_weight_ptr,
    x_weight_ptr,
    planes,
    tile_h,
    tile_w,
    out_h,
    out_w,
    j_max,
    BLOCK: tl.constexpr,
    OPAQUE_MUL: tl.constexpr,
    USE_TILE_INDEX: tl.constexpr,
):
    plane = tl.program_id(0).to(tl.int64)
    pixel = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = pixel < out_h * out_w
    y = pixel // out_w
    x = pixel % out_w
    # per canvas row / column: tile index, coordinate in it, coordinate in the
    # neighbour it blends with (-1: none)
    tile_i = tl.load(y_index_ptr + y * 3, mask=live, other=0)
    tile_y = tl.load(y_index_ptr + y * 3 + 1, mask=live, other=0)
    up_y = tl.load(y_index_ptr + y * 3 + 2, mask=live, other=-1)
    tile_j = tl.load(x_index_ptr + x * 3, mask=live, other=0)
    tile_x = tl.load(x_index_ptr + x * 3 + 1, mask=live, other=0)
    left_x = tl.load(x_index_ptr + x * 3 + 2, mask=live, other=-1)
    plane_size = tile_h * tile_w
    tile = (tile_i * j_max + tile_j).to(tl.int64)
    if USE_TILE_INDEX:
        slot = tl.load(tile_index_ptr + tile, mask=live, other=0).to(tl.int64)
    else:
        slot = tile
    base = tiles_ptr + (slot * planes + plane) * plane_size
    value = tl.load(base + tile_y * tile_w + tile_x, mask=live, other=0.0).to(
        tl.float32
    )

    blend_y = live & (up_y >= 0)
    if USE_TILE_INDEX:
        up_slot = tl.load(tile_index_ptr + tile - j_max, mask=blend_y, other=0).to(
            tl.int64
        )
    else:
        up_slot = tile - j_max
    up = tl.load(
        tiles_ptr + (up_slot * planes + plane) * plane_size + up_y * tile_w + tile_x,
        mask=blend_y,
        other=0.0,
    ).to(tl.float32)
    weight_a = tl.load(y_weight_ptr + y * 2, mask=blend_y, other=0.0)
    weight_b = tl.load(y_weight_ptr + y * 2 + 1, mask=blend_y, other=0.0)
    if OPAQUE_MUL:
        blended_y = mul_rn_f32(up, weight_a) + mul_rn_f32(value, weight_b)
    else:
        blended_y = up * weight_a + value * weight_b
    value = tl.where(blend_y, blended_y, value)

    blend_x = live & (left_x >= 0)
    if USE_TILE_INDEX:
        left_slot = tl.load(tile_index_ptr + tile - 1, mask=blend_x, other=0).to(
            tl.int64
        )
    else:
        left_slot = tile - 1
    left = tl.load(
        tiles_ptr + (left_slot * planes + plane) * plane_size + tile_y * tile_w + left_x,
        mask=blend_x,
        other=0.0,
    ).to(tl.float32)
    weight_a = tl.load(x_weight_ptr + x * 2, mask=blend_x, other=0.0)
    weight_b = tl.load(x_weight_ptr + x * 2 + 1, mask=blend_x, other=0.0)
    if OPAQUE_MUL:
        blended_x = mul_rn_f32(left, weight_a) + mul_rn_f32(value, weight_b)
    else:
        blended_x = left * weight_a + value * weight_b
    value = tl.where(blend_x, blended_x, value)
    tl.store(out_ptr + plane * out_h * out_w + pixel, value, mask=live)


def _axis_tables(
    size: int, overlaps: tuple[int, ...], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[canvas, 3]`` int32 (tile, coordinate, neighbour coordinate) and
    ``[canvas, 2]`` FP32 (neighbour weight, own weight) along one axis."""
    index, weight = [], []
    last = len(overlaps)
    for tile, kept in enumerate(
        size - (overlaps[t] if t < last else 0) for t in range(last + 1)
    ):
        extent = min(size, overlaps[tile - 1]) if tile else 0
        coordinate = torch.arange(kept, device=device, dtype=torch.int32)
        neighbour = torch.where(coordinate < extent, size - extent + coordinate, -1)
        index.append(
            torch.stack(
                (torch.full_like(coordinate, tile), coordinate, neighbour), 1
            ).to(torch.int32)
        )
        ramp = torch.zeros(kept, 2, device=device, dtype=torch.float32)
        if extent:
            # the expressions of AutoencoderKL.blend, on the tiles' device; an
            # overlap wider than the part of this tile that is kept blends only
            # the kept rows
            positions = torch.arange(extent, device=device, dtype=torch.float32)
            blended = min(extent, kept)
            ramp[:blended, 0] = (1 - positions / extent)[:blended]
            ramp[:blended, 1] = (positions / extent)[:blended]
        weight.append(ramp)
    return torch.cat(index).contiguous(), torch.cat(weight).contiguous()


_TABLES: dict[tuple, tuple[torch.Tensor, ...]] = {}
_ORDER_TABLES: dict[tuple[tuple[int, ...], torch.device], torch.Tensor] = {}


def h3_vae_assemble_tiles(
    tiles: torch.Tensor,
    i_max: int,
    j_max: int,
    y_overlap: tuple[int, ...],
    x_overlap: tuple[int, ...],
    *,
    tile_order: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Blend, crop and place ``[num_slots, ..., h, w]`` tiles into an FP32
    ``[..., H, W]`` canvas.

    Input tiles may be FP32, FP16, or BF16; half inputs are promoted to FP32 in
    registers before blending, bitwise identical to ``tile.float()`` followed by
    eager FP32 assembly. When ``tile_order`` is supplied, row-major tile
    ``i * j_max + j`` is read from slot ``tile_order[i * j_max + j]`` of
    ``tiles``, avoiding a gather-reorder copy.
    """
    num_tiles = i_max * j_max
    if not (
        tiles.is_cuda
        and tiles.ndim >= 3
        and i_max > 0
        and j_max > 0
        and tiles.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and tiles.is_contiguous()
        and len(y_overlap) == i_max - 1
        and len(x_overlap) == j_max - 1
    ):
        raise RuntimeError("unsupported input for the H3 VAE tile assembly")
    if tile_order is None:
        if tiles.shape[0] != num_tiles:
            raise RuntimeError("unsupported input for the H3 VAE tile assembly")
        tile_index = None
    else:
        if len(tile_order) != num_tiles or any(
            idx < 0 or idx >= tiles.shape[0] for idx in tile_order
        ):
            raise RuntimeError("invalid tile_order for the H3 VAE tile assembly")
        order_key = (tile_order, tiles.device)
        tile_index = _ORDER_TABLES.get(order_key)
        if tile_index is None:
            tile_index = torch.tensor(
                tile_order, device=tiles.device, dtype=torch.int32
            )
            _ORDER_TABLES[order_key] = tile_index

    tile_h, tile_w = tiles.shape[-2:]
    key = (tile_h, tile_w, y_overlap, x_overlap, tiles.device)
    tables = _TABLES.get(key)
    if tables is None:
        tables = (
            *_axis_tables(tile_h, y_overlap, tiles.device),
            *_axis_tables(tile_w, x_overlap, tiles.device),
        )
        _TABLES[key] = tables
    y_index, y_weight, x_index, x_weight = tables
    out_h, out_w = y_index.shape[0], x_index.shape[0]
    lead = tiles.shape[1:-2]
    planes = 1
    for dim in lead:
        planes *= dim
    out = torch.empty((*lead, out_h, out_w), device=tiles.device, dtype=torch.float32)
    use_tile_index = tile_index is not None
    with torch.cuda.device(tiles.device):
        _tile_assemble_kernel[(planes, triton.cdiv(out_h * out_w, _BLOCK))](
            out,
            tiles,
            tile_index if use_tile_index else y_index,
            y_index,
            x_index,
            y_weight,
            x_weight,
            planes,
            tile_h,
            tile_w,
            out_h,
            out_w,
            j_max,
            BLOCK=_BLOCK,
            OPAQUE_MUL=torch.version.hip is None,
            USE_TILE_INDEX=use_tile_index,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


__all__ = ["h3_vae_assemble_tiles"]
