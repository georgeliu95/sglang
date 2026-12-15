# SPDX-License-Identifier: Apache-2.0
"""Speed-aware uneven contiguous row partitioning for MiniMax-H3 Ulysses SP."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import math
import os
import statistics
from collections.abc import Callable, Iterable, Iterator

import msgspec
import torch
import torch.distributed as dist

LOGGER = logging.getLogger(__name__)

GROUP_ALIGN = 64
DEFAULT_GRANULE = 128
DEFAULT_CAPACITY_GRANULES = 2
_MAX_WORLD = 8

# Measured GB10 48-SM deployed row-parallel GEMM graph medians (ms, qkv/oproj/fc1/fc2).
GB10_MEASURED_CURVE_MS: dict[int, float] = {
    4352: 19.649472,
    4416: 20.229488,
    4480: 20.350945,
    4544: 20.117888,
    4608: 20.137648,
    4672: 21.654016,
    4736: 21.655313,
    4800: 21.796000,
    4864: 21.803000,
    4928: 22.217000,
    4992: 22.247000,
    5056: 22.526000,
    5120: 22.443000,
}


class RowPartition(msgspec.Struct, frozen=True):
    """Per-rank contiguous row ranges aligned to 64, sharing one resident buffer capacity."""

    offsets: tuple[int, ...]
    capacity: int
    granule: int = DEFAULT_GRANULE

    def __post_init__(self) -> None:
        if len(self.offsets) < 2 or self.offsets[0] != 0:
            raise ValueError(f"invalid RowPartition offsets {self.offsets}")
        if len(self.offsets) - 1 > _MAX_WORLD:
            raise ValueError(
                f"RowPartition supports at most {_MAX_WORLD} ranks, got {len(self.offsets) - 1}"
            )
        if self.granule <= 0 or self.granule % GROUP_ALIGN != 0:
            raise ValueError(f"invalid granule {self.granule}")
        if self.capacity <= 0 or self.capacity % GROUP_ALIGN != 0:
            raise ValueError(f"invalid capacity {self.capacity}")
        prev = 0
        for r, stop in enumerate(self.offsets[1:]):
            n = stop - prev
            if n <= 0 or n % GROUP_ALIGN != 0 or n > self.capacity:
                raise ValueError(f"invalid rank {r} rows {n} (capacity={self.capacity})")
            prev = stop

    @property
    def world(self) -> int:
        return len(self.offsets) - 1

    @property
    def total(self) -> int:
        return self.offsets[-1]

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(self.offsets[r + 1] - self.offsets[r] for r in range(self.world))

    def start(self, rank: int) -> int:
        return self.offsets[rank]

    def stop(self, rank: int) -> int:
        return self.offsets[rank + 1]

    def rows(self, rank: int) -> int:
        return self.offsets[rank + 1] - self.offsets[rank]

    def owner(self, row: int) -> int:
        if not 0 <= row < self.total:
            raise IndexError(f"row {row} out of range [0, {self.total})")
        return sum(int(row >= b) for b in self.offsets[1:-1])

    def uniform(self) -> bool:
        c0 = self.rows(0)
        return all(self.rows(r) == c0 for r in range(1, self.world))

    def padded_offsets(self, max_world: int = _MAX_WORLD) -> tuple[int, ...]:
        if self.world > max_world:
            raise ValueError(f"world {self.world} > max_world {max_world}")
        return self.offsets + (self.total,) * (max_world - self.world)

    def offsets_tensor(
        self, device: torch.device | str = "cpu", dtype: torch.dtype = torch.int32
    ) -> torch.Tensor:
        return torch.tensor(self.offsets, dtype=dtype, device=device)

    def validate_used(self, used: int) -> None:
        if not 0 < used <= self.total or used <= self.offsets[-2]:
            raise ValueError(f"invalid used={used} for offsets={self.offsets}")

    @classmethod
    def from_counts(
        cls,
        counts: Iterable[int],
        *,
        capacity: int | None = None,
        granule: int = DEFAULT_GRANULE,
    ) -> RowPartition:
        counts_t = tuple(int(c) for c in counts)
        if not counts_t:
            raise ValueError("RowPartition requires at least one rank")
        offsets = [0]
        for c in counts_t:
            offsets.append(offsets[-1] + c)
        cap = max(counts_t) if capacity is None else int(capacity)
        return cls(tuple(offsets), cap, granule=granule)

    @classmethod
    def uniform_partition(
        cls,
        world: int,
        shard: int,
        *,
        capacity: int | None = None,
        granule: int = DEFAULT_GRANULE,
    ) -> RowPartition:
        cap = shard if capacity is None else int(capacity)
        return cls(tuple(r * shard for r in range(world + 1)), cap, granule=granule)

    @classmethod
    def balanced_partition(
        cls,
        world: int,
        total: int,
        *,
        capacity: int | None = None,
        granule: int = DEFAULT_GRANULE,
    ) -> RowPartition:
        """Closest-to-uniform 64-aligned partition for any total divisible by 64."""
        if total % GROUP_ALIGN != 0:
            raise ValueError(f"total {total} must be a multiple of {GROUP_ALIGN}")
        blocks = total // GROUP_ALIGN
        if blocks < world:
            raise ValueError(f"total {total} has fewer than {world} 64-row blocks")
        q, rem = divmod(blocks, world)
        counts = [(q + (1 if r < rem else 0)) * GROUP_ALIGN for r in range(world)]
        return cls.from_counts(counts, capacity=capacity, granule=granule)


def capacity_for(
    max_seq: int,
    world: int,
    *,
    granule: int = DEFAULT_GRANULE,
    extra_granules: int = DEFAULT_CAPACITY_GRANULES,
) -> int:
    """Resident per-rank row capacity ceil_64(ceil(max_seq / world)) + K * G."""
    base = -(-max_seq // world)
    base = -(-base // GROUP_ALIGN) * GROUP_ALIGN
    return base + max(0, int(extra_granules)) * int(granule)


_ACTIVE_PARTITION: contextvars.ContextVar[RowPartition | None] = contextvars.ContextVar(
    "minimax_h3_active_row_partition", default=None
)


def active_row_partition() -> RowPartition | None:
    return _ACTIVE_PARTITION.get()


@contextlib.contextmanager
def use_row_partition(partition: RowPartition | None) -> Iterator[None]:
    token = _ACTIVE_PARTITION.set(partition)
    try:
        yield
    finally:
        _ACTIVE_PARTITION.reset(token)


def _default_extra_granules() -> int:
    raw = os.environ.get("SGLANG_H3_ROW_PARTITION_K")
    return DEFAULT_CAPACITY_GRANULES if raw is None else max(0, int(raw))


def parse_env_partition(
    seq_len: int,
    world: int,
    used: int,
    *,
    granule: int = DEFAULT_GRANULE,
    extra_granules: int | None = None,
    env_value: str | None = None,
) -> RowPartition | None:
    raw = os.environ.get("SGLANG_H3_ROW_PARTITION") if env_value is None else env_value
    if not raw:
        return None
    if extra_granules is None:
        extra_granules = _default_extra_granules()
    parts = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if len(parts) != world:
        raise ValueError(
            f"SGLANG_H3_ROW_PARTITION has {len(parts)} ranks, expected {world}: {raw!r}"
        )
    if sum(parts) != seq_len:
        raise ValueError(
            f"SGLANG_H3_ROW_PARTITION sum {sum(parts)} != seq_len {seq_len}: {raw!r}"
        )
    cap = max(
        capacity_for(seq_len, world, granule=granule, extra_granules=extra_granules),
        max(parts),
    )
    partition = RowPartition.from_counts(parts, capacity=cap, granule=granule)
    partition.validate_used(used)
    return partition


def logical_to_capacity_positions(
    pos: torch.Tensor, partition: RowPartition
) -> torch.Tensor:
    """Map logical packed-sequence row indices into a capacity-padded [world * capacity, ...] gather."""
    if partition.uniform() and partition.rows(0) == partition.capacity:
        return pos
    pos_i64 = pos.to(dtype=torch.long)
    offsets = partition.offsets_tensor(device=pos_i64.device, dtype=torch.long)
    owners = torch.zeros_like(pos_i64)
    for b in partition.offsets[1:-1]:
        owners = owners + (pos_i64 >= b).to(dtype=torch.long)
    local = pos_i64 - offsets.index_select(0, owners)
    return owners * partition.capacity + local


def gb10_cost_curve(m: int) -> float:
    pts = sorted(GB10_MEASURED_CURVE_MS.items())
    if m in GB10_MEASURED_CURVE_MS:
        gemm = GB10_MEASURED_CURVE_MS[m]
    elif m < pts[0][0]:
        gemm = pts[0][1] * (m / pts[0][0])
    elif m > pts[-1][0]:
        gemm = pts[-1][1] * (m / pts[-1][0])
    else:
        lo = max(p for p in pts if p[0] <= m)
        hi = min(p for p in pts if p[0] >= m)
        gemm = lo[1] + (hi[1] - lo[1]) * (m - lo[0]) / max(1, hi[0] - lo[0])
    # Add ~2.5 ms linear row-local elementwise (norm/rope/quant) overhead at M=4736.
    return gemm + 2.5 * (m / 4736.0)


def linear_cost_curve(m: int) -> float:
    return float(m)


def _robust_median_and_se(samples: list[float]) -> tuple[float, float]:
    valid = [float(x) for x in samples if math.isfinite(x) and x > 0.0]
    if not valid:
        return 0.0, 0.0
    if len(valid) == 1:
        return valid[0], 0.0
    med = float(statistics.median(valid))
    trimmed = [x for x in valid if x <= 2.0 * med]
    if len(trimmed) < 2:
        trimmed = valid
    med = float(statistics.median(trimmed))
    se = float(statistics.stdev(trimmed)) / math.sqrt(len(trimmed))
    return med, se


def solve_row_partition(
    measured_ms: list[float],
    current_counts: list[int],
    *,
    used: int,
    capacity: int,
    granule: int = DEFAULT_GRANULE,
    cost_fn: Callable[[int], float] | None = None,
    min_rows: int = 1024,
) -> tuple[RowPartition, float]:
    """Deterministic LB-BSP solver minimizing max_r t_r(n_r) on a 64-aligned grid."""
    world = len(measured_ms)
    total = sum(current_counts)
    t_curve = cost_fn or linear_cost_curve
    step = (
        granule
        if (total % granule == 0 and all(c % granule == 0 for c in current_counts))
        else GROUP_ALIGN
    )
    eff_min = min(min_rows, min(current_counts))
    lo = max(step, (eff_min // step) * step)
    hi = (capacity // step) * step
    grid = list(range(lo, hi + 1, step))
    if not grid or grid[-1] * world < total or lo * world > total:
        return (
            RowPartition.from_counts(current_counts, capacity=capacity, granule=granule),
            max(measured_ms),
        )

    scales = [
        ms / max(1e-9, t_curve(n0))
        for ms, n0 in zip(measured_ms, current_counts, strict=True)
    ]

    def rank_time(r: int, n: int) -> float:
        return t_curve(n) * scales[r]

    # Keep all padding rows strictly inside the last rank (used > total - n[-1]).
    pad_rows = total - used
    min_last = max(lo, ((pad_rows + step) // step) * step)

    cands = sorted({rank_time(r, n) for r in range(world) for n in grid})
    chosen: list[int] | None = None
    for c in cands:
        n: list[int] = []
        ok = True
        for r in range(world):
            r_lo = min_last if r == world - 1 else lo
            feasible = [m for m in grid if m >= r_lo and rank_time(r, m) <= c + 1e-12]
            if not feasible:
                ok = False
                break
            n.append(max(feasible))
        if ok and sum(n) >= total:
            chosen = n
            break
    if chosen is None:
        return (
            RowPartition.from_counts(current_counts, capacity=capacity, granule=granule),
            max(measured_ms),
        )

    surplus = sum(chosen) - total
    while surplus > 0:
        best_r: int | None = None
        best_key: tuple[float, float, int] | None = None
        for r in range(world):
            r_lo = min_last if r == world - 1 else lo
            if chosen[r] - step < r_lo:
                continue
            new_t = rank_time(r, chosen[r] - step)
            others_max = max(
                (rank_time(i, chosen[i]) for i in range(world) if i != r),
                default=0.0,
            )
            new_makespan = max(others_max, new_t)
            key = (
                round(new_makespan, 9),
                -round(rank_time(r, chosen[r]), 9),
                -chosen[r],
            )
            if best_key is None or key < best_key:
                best_key = key
                best_r = r
        if best_r is None:
            break
        chosen[best_r] -= step
        surplus -= step

    if surplus != 0 or sum(chosen) != total:
        return (
            RowPartition.from_counts(current_counts, capacity=capacity, granule=granule),
            max(measured_ms),
        )
    crit = max(rank_time(r, chosen[r]) for r in range(world))
    part = RowPartition.from_counts(chosen, capacity=capacity, granule=granule)
    part.validate_used(used)
    return part, crit


class RowPartitionController:
    """Cross-request LB-BSP feedback state exchanging (median_ms, n_r, se_ms) over Gloo."""

    def __init__(
        self,
        *,
        granule: int = DEFAULT_GRANULE,
        extra_granules: int = DEFAULT_CAPACITY_GRANULES,
        cost_fn: Callable[[int], float] | None = None,
    ) -> None:
        self.granule = granule
        self.extra_granules = extra_granules
        self.cost_fn = cost_fn
        self._partitions: dict[tuple[int, int, int], RowPartition] = {}

    def current(self, seq_len: int, world: int, used: int) -> RowPartition:
        key = (seq_len, world, used)
        p = self._partitions.get(key)
        if p is not None:
            return p
        cap = capacity_for(
            seq_len, world, granule=self.granule, extra_granules=self.extra_granules
        )
        p = RowPartition.balanced_partition(
            world, seq_len, capacity=cap, granule=self.granule
        )
        p.validate_used(used)
        self._partitions[key] = p
        return p

    def update(
        self,
        *,
        seq_len: int,
        world: int,
        used: int,
        local_samples_ms: list[float],
        local_rows: int,
        gloo_group: dist.ProcessGroup | None,
    ) -> RowPartition:
        cur = self.current(seq_len, world, used)
        med, se = _robust_median_and_se(local_samples_ms)
        local_record = (med, int(local_rows), se)
        if gloo_group is not None and dist.get_world_size(gloo_group) == world:
            gathered: list[tuple[float, int, float] | None] = [None] * world
            dist.all_gather_object(gathered, local_record, group=gloo_group)
            records = [r for r in gathered if r is not None]
        else:
            records = [local_record] * world
        if len(records) != world or any(r[0] <= 0.0 for r in records):
            return cur
        meds = [r[0] for r in records]
        counts = [r[1] for r in records]
        ses = [r[2] for r in records]
        if sum(counts) != seq_len:
            return cur

        cand, cand_crit = solve_row_partition(
            meds,
            counts,
            used=used,
            capacity=cur.capacity,
            granule=self.granule,
            cost_fn=self.cost_fn,
        )
        cur_crit = max(meds)
        noise_floor = 2.0 * max(ses)
        if cand != cur and (cur_crit - cand_crit) > noise_floor:
            LOGGER.info(
                "MiniMax-H3 RowPartition update: %s -> %s (crit %.3f -> %.3f ms, noise %.3f ms, meds=%s)",
                counts,
                list(cand.counts),
                cur_crit,
                cand_crit,
                noise_floor,
                [round(m, 3) for m in meds],
            )
            self._partitions[(seq_len, world, used)] = cand
            return cand
        LOGGER.info(
            "MiniMax-H3 RowPartition kept: %s (crit %.3f ms, cand=%s %.3f ms, noise %.3f ms, meds=%s)",
            counts,
            cur_crit,
            list(cand.counts),
            cand_crit,
            noise_floor,
            [round(m, 3) for m in meds],
        )
        return cur


_DEFAULT_CONTROLLER: RowPartitionController | None = None


def get_row_partition_controller() -> RowPartitionController:
    global _DEFAULT_CONTROLLER
    if _DEFAULT_CONTROLLER is None:
        is_gb10 = (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (12, 1)
            and torch.cuda.get_device_properties(0).multi_processor_count == 48
        )
        _DEFAULT_CONTROLLER = RowPartitionController(
            granule=DEFAULT_GRANULE,
            extra_granules=_default_extra_granules(),
            cost_fn=gb10_cost_curve if is_gb10 else linear_cost_curve,
        )
    return _DEFAULT_CONTROLLER


def resolve_row_partition(
    seq_len: int,
    world: int,
    used: int,
    *,
    granule: int = DEFAULT_GRANULE,
    extra_granules: int | None = None,
    controller: RowPartitionController | None = None,
) -> RowPartition | None:
    if seq_len % GROUP_ALIGN != 0 or seq_len < world * GROUP_ALIGN:
        return None
    if extra_granules is None:
        extra_granules = _default_extra_granules()
    pinned = parse_env_partition(
        seq_len, world, used, granule=granule, extra_granules=extra_granules
    )
    if pinned is not None:
        return pinned
    if controller is not None:
        return controller.current(seq_len, world, used)
    cap = capacity_for(seq_len, world, granule=granule, extra_granules=extra_granules)
    p = RowPartition.balanced_partition(world, seq_len, capacity=cap, granule=granule)
    p.validate_used(used)
    return p
