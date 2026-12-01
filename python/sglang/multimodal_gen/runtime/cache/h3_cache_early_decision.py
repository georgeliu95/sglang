# SPDX-License-Identifier: Apache-2.0
"""Cache-DiT's residual-diff decision for MiniMax-H3 on the NCCL-free GB10 delivery, without a host round trip or a
whole-shard reduction on the critical path.

Cache-DiT (DBCache, Fn = 1) decides after the first block of every step whether to skip the remaining blocks:
diff = mean|t1 - t2| / mean|t1| < threshold, where t1 is the first block's residual stored at the last computed step
and t2 this step's. Under sequence parallelism every rank holds a contiguous row shard of equal size, so the quantity
is (sum over ranks of sum|t1 - t2|) / (sum over ranks of sum|t1|). Without this module SGLang's patched similarity
reduces the two means of the whole shard after the block, sends them to the host (.cpu(), which drains the stream) and
through a Gloo all-reduce, and the GPU idles until the host has the answer and launches the next work.

Here the first block's FFN tail runs in two row batches: every row of the shard but the last _MIN_BATCH_ROWS, then
those. Every operation there is row-local and both GEMMs stay on the same kernel, so the output is the same bytes.

The sums are FP32 over the BF16 residual elements (t2 = BF16(output - input) as Cache-DiT stores it, |BF16(t1 - t2)|),
formed by one streaming kernel per range (_residual_sums_kernel). The two exchanges are spark_rdma all-gathers (a
2-float SparkCommunicator, summed on every rank in rank order). They are stream-ordered like the SP logits gather, and
only the main thread enqueues them:

- **First exchange.** On a side stream behind an event recorded when the first batch is done, enqueued after the
  second batch's kernels: it runs while the GPU computes the second batch and completes well before it. It gathers
  sum|t1 - t2| over the first batch's rows and sum|t1| over the whole shard (t1 is known before the step).
  |t1 - t2| is non-negative, so a partial sum that already reaches the threshold proves a miss. The host reads the
  result from pinned memory (an event wait, not a stream drain) and goes on launching the next block.
- **Second exchange.** After the block, the side stream sums |t1 - t2| over the last rows; that sum alone (the
  shard's sum|t1| came with the first exchange; the communicator's second float stays 0) is exchanged only when the
  first cannot prove a miss (hits, misses near the threshold). Every rank sees the same gathered sums, so every rank
  makes the same choice.

The final numerator is the first exchange's total plus the gathered non-negative tails, and addition is monotone, so
the final diff is never below the partial one: a miss proven early is the miss the full sums give, and the decision
does not depend on where the shard is split. Sums, not means, also stay exact with shards of unequal length. The
quantity is the patched similarity's residual diff from FP32 sums of the BF16 residual elements, more precise than the
BF16 means the Gloo path (and Cache-DiT's own similarity) reduces.
"""

from __future__ import annotations

import math
import threading
import time
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import round_bf16_to_fp32
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
        GroupCoordinator,
    )

logger = init_logger(__name__)

# The second batch: the GB10 CuTe FP8 GEMM's minimum M (its eligible() floor), so both GEMMs keep that kernel (another
# kernel's rounding differs and the output would no longer be the same bytes). The first batch takes the rest of the
# shard, rounded down to _ROW_ALIGN rows, so the first exchange sees as much of the residual as the second batch can
# still hide: on H3's 8-rank shards (4736 rows) 3712 rows, about 80 % of the diff.
_MIN_BATCH_ROWS = 1024
_ROW_ALIGN = 64
# An exchange that has not completed after this long is reported as an error instead of holding the run: every rank
# reaches it within milliseconds of the others, so the wait is a lost peer or a transport fault.
_EXCHANGE_TIMEOUT_S = 120.0
# Elements per program of _residual_sums_kernel: _SUM_BLOCK lanes, _SUM_ITERS iterations.
_SUM_BLOCK = 2048
_SUM_ITERS = 16

_lock = threading.Lock()
_exchanges: dict[tuple[int, ...], _Exchange] = {}
_pending: list[DecisionProbe | None] = [None]


def first_batch_rows(rows: int) -> int | None:
    """Rows of the first batch for a shard of `rows`, or None when two batches would drop below the GEMM floor."""
    first = (rows - _MIN_BATCH_ROWS) // _ROW_ALIGN * _ROW_ALIGN
    return first if first >= _MIN_BATCH_ROWS else None


@triton.jit
def _residual_sums_kernel(
    t1_ptr,
    out_ptr,
    inp_ptr,
    partials_ptr,
    start,
    diff_start,
    diff_stop,
    stop,
    MAGNITUDE: tl.constexpr,
    BLOCK: tl.constexpr,
    ITERS: tl.constexpr,
):
    """Per program, over the flat elements [start + pid * BLOCK * ITERS, ...) below `stop`: the FP32 sum of
    |BF16(t1 - BF16(out - inp))| over those in [diff_start, diff_stop), and (MAGNITUDE) the FP32 sum of |t1|."""
    pid = tl.program_id(0).to(tl.int64)
    base = start + pid * (BLOCK * ITERS)
    lanes = tl.arange(0, BLOCK)
    diff = tl.zeros([BLOCK], dtype=tl.float32)
    magnitude = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(ITERS):
        offs = base + i * BLOCK + lanes
        live = offs < stop
        a = tl.load(t1_ptr + offs, mask=live, other=0.0).to(tl.float32)
        in_diff = live & (offs >= diff_start) & (offs < diff_stop)
        o = tl.load(out_ptr + offs, mask=in_diff, other=0.0).to(tl.float32)
        x = tl.load(inp_ptr + offs, mask=in_diff, other=0.0).to(tl.float32)
        t2 = round_bf16_to_fp32(o - x)
        diff += tl.where(in_diff, tl.abs(round_bf16_to_fp32(a - t2)), 0.0)
        if MAGNITUDE:
            magnitude += tl.abs(a)
    tl.store(partials_ptr + pid * 2, tl.sum(diff, axis=0))
    tl.store(partials_ptr + pid * 2 + 1, tl.sum(magnitude, axis=0))


def residual_sums(
    t1: torch.Tensor,
    output: torch.Tensor,
    block_input: torch.Tensor,
    rows: tuple[int, int],
    magnitude: bool,
    result: torch.Tensor,
) -> None:
    """On the current stream: result (2 FP32) = [sum|t1 - t2| over rows [rows[0], rows[1]), sum|t1| over the whole
    shard if magnitude else 0], t2 = BF16(output - block_input). All three are contiguous [T, H] BF16."""
    cols = t1.shape[1]
    diff_start, diff_stop, stop = rows[0] * cols, rows[1] * cols, t1.numel()
    start = 0 if magnitude else diff_start
    programs = triton.cdiv(stop - start, _SUM_BLOCK * _SUM_ITERS)
    partials = torch.empty(programs * 2, dtype=torch.float32, device=t1.device)
    with torch.get_device_module().device(t1.device):
        _residual_sums_kernel[(programs,)](
            t1,
            output,
            block_input,
            partials,
            start,
            diff_start,
            diff_stop,
            stop,
            MAGNITUDE=magnitude,
            BLOCK=_SUM_BLOCK,
            ITERS=_SUM_ITERS,
            num_warps=8,
        )
    torch.sum(partials.view(programs, 2), dim=0, out=result)


def _ratio(numerator: float, magnitude: float) -> float:
    return numerator / magnitude if magnitude > 0.0 else math.inf


def _wait(event: torch.cuda.Event, what: str) -> None:
    """Host wait for one exchange's event (no stream drain), failing after _EXCHANGE_TIMEOUT_S."""
    deadline = time.monotonic() + _EXCHANGE_TIMEOUT_S
    while not event.query():
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"MiniMax H3 Cache-DiT decision: {what} did not complete in {_EXCHANGE_TIMEOUT_S:.0f} s"
            )
        time.sleep(0)


class _Slot:
    """Device buffers and pinned results of one decision's two exchanges (two slots alternate)."""

    def __init__(self, world: int, device: torch.device) -> None:
        self.sums = [
            torch.zeros(2, dtype=torch.float32, device=device) for _ in range(2)
        ]
        self.gathered = [
            torch.zeros(world * 2, dtype=torch.float32, device=device) for _ in range(2)
        ]
        self.host = [
            torch.zeros(2, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self.done: list[torch.cuda.Event | None] = [None, None]

    def reuse(self) -> _Slot:
        # Last used two decisions ago: its exchanges completed long since. Its device buffers are only touched on
        # the side stream, in order.
        for index, event in enumerate(self.done):
            if event is not None:
                _wait(event, f"exchange {index + 1} of an earlier decision")
        self.done = [None, None]
        return self


class _Exchange:
    """One per rank set: the side stream, the 2-float spark_rdma all-gather and two alternating result slots."""

    def __init__(self, comm, world: int, *, log: bool = False) -> None:
        """comm: an all-gather of 2 float32 per rank over `world` ranks (spark_rdma's SparkCommunicator); log: one
        line per decision (group rank 0)."""
        self.world = world
        self.comm = comm
        self.log = log
        self.device = comm.device
        self.stream = torch.cuda.Stream(self.device)
        self.slots = [_Slot(world, self.device) for _ in range(2)]
        self.turn = 0

    def slot(self) -> _Slot:
        slot = self.slots[self.turn]
        self.turn ^= 1
        return slot.reuse()

    def gather(self, slot: _Slot, index: int) -> None:
        """On the side stream (current): all-gather the slot's sums, total them in rank order into pinned memory."""
        self.comm.all_gather(slot.sums[index], slot.gathered[index])
        slot.host[index].copy_(
            slot.gathered[index].view(self.world, 2).sum(dim=0), non_blocking=True
        )
        done = torch.cuda.Event()
        done.record(self.stream)
        slot.done[index] = done


def exchange_for(coordinator: GroupCoordinator) -> _Exchange:
    from sglang.multimodal_gen.runtime.distributed.spark_collectives import (
        small_all_gather_communicator,
    )

    key = tuple(coordinator.ranks)
    with _lock:
        exchange = _exchanges.get(key)
        if exchange is None:
            comm = small_all_gather_communicator(coordinator, 2)
            exchange = _exchanges[key] = _Exchange(
                comm, coordinator.world_size, log=coordinator.rank_in_group == 0
            )
            logger.info(
                "MiniMax H3 Cache-DiT: early decision exchange over spark_rdma (%d ranks)",
                exchange.world,
            )
        return exchange


class DecisionProbe:
    """One step's decision inputs: the stored residual t1, the first block's input (its output minus the input is t2)
    and the threshold. The first block reports its output rows on the main stream (first_rows_done after the first
    batch, all_rows_done at its end); decide() waits for the exchanges' pinned results."""

    def __init__(
        self,
        exchange: _Exchange,
        t1: torch.Tensor,
        block_input: torch.Tensor,
        threshold: float,
    ) -> None:
        self.exchange = exchange
        self.t1 = t1
        self.block_input = block_input
        self.threshold = threshold
        self.slot = exchange.slot()
        self.first: tuple[int, torch.cuda.Event] | None = None
        self.complete = False

    def first_rows_done(self, rows: torch.Tensor) -> None:
        """rows: the first block's final output rows [0, n), n = first_batch_rows of the shard. Only marks the point;
        the sums and the exchange are enqueued by all_rows_done, after the second batch's kernels."""
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.exchange.device))
        self.first = (rows.shape[0], event)

    def all_rows_done(self, output: torch.Tensor) -> None:
        """output: the first block's whole output (contiguous). Enqueues the first exchange (behind the first batch's
        event) and the second exchange's local sum, |t1 - t2| over the last rows (behind the block's end)."""
        exchange, slot = self.exchange, self.slot
        n, first_done = self.first
        rows = output.shape[0]
        t1, block_input = self.t1, self.block_input
        side = exchange.stream
        block_done = torch.cuda.Event()
        block_done.record(torch.cuda.current_stream(exchange.device))
        with torch.cuda.stream(side):
            for tensor in (output, block_input, t1):
                tensor.record_stream(side)
            side.wait_event(first_done)
            residual_sums(t1, output, block_input, (0, n), True, slot.sums[0])
            exchange.gather(slot, 0)
            side.wait_event(block_done)
            residual_sums(t1, output, block_input, (n, rows), False, slot.sums[1])
        self.complete = True

    def decide(self, threshold: float) -> tuple[bool, float]:
        """(cache hit, residual diff). A miss proven by the first batch reports its partial diff, a lower bound;
        otherwise the second exchange runs (on every rank alike: they all hold the same first result)."""
        if threshold != self.threshold:
            raise RuntimeError(
                f"Cache-DiT threshold changed within a step: {self.threshold} -> {threshold}"
            )
        exchange, slot = self.exchange, self.slot
        _wait(slot.done[0], "the first exchange")
        partial, magnitude = slot.host[0].tolist()
        partial_diff = _ratio(partial, magnitude)
        if not partial_diff < threshold:
            if exchange.log:
                logger.info(
                    "H3 Cache-DiT decision: miss proven by the first rows (partial diff %.5f)",
                    partial_diff,
                )
            return False, partial_diff
        with torch.cuda.stream(exchange.stream):
            exchange.gather(slot, 1)
        _wait(slot.done[1], "the second exchange")
        diff = _ratio(partial + slot.host[1][0].item(), magnitude)
        if exchange.log:
            logger.info(
                "H3 Cache-DiT decision: %s after all rows (diff %.5f, first-rows partial %.5f)",
                "hit" if diff < threshold else "miss",
                diff,
                partial_diff,
            )
        return diff < threshold, diff


def install(coordinator: GroupCoordinator) -> int:
    """Wrap Cache-DiT's call of the first blocks on its block classes. Cache-DiT keeps its CachedBlocks in the
    closure of the transformer's patched forward and mocks them into the block attribute only during a forward, so
    they are not submodules to find at enable time. The wrapper arms a probe only for a first block that can report
    its rows (MiniMaxH3DiTBlock._cache_early_probe); other models keep Cache-DiT's call. Returns the classes wrapped
    now (0 when already done).

    The exchange (its communicator) is opened here, on every rank at the same point, so its host memory is taken from
    the Spark RDMA host pool now and not in the middle of a step."""
    from cache_dit.caching.cache_blocks import pattern_3_4_5, pattern_base

    wrapped = sum(
        wrap_call_Fn_blocks(cls, coordinator)
        for cls in (
            pattern_3_4_5.CachedBlocks_Pattern_3_4_5,
            pattern_base.CachedBlocks_Pattern_Base,
        )
    )
    exchange_for(coordinator)
    return wrapped


def wrap_call_Fn_blocks(cls, coordinator: GroupCoordinator) -> int:
    original = cls.__dict__.get("call_Fn_blocks")
    if original is None or getattr(original, "_h3_early_decision", False):
        return 0

    def call_Fn_blocks(self, hidden_states, *args, **kwargs):
        # Inside Cache-DiT's forward: its context is set, so the Fn range resolves.
        blocks = list(self._Fn_blocks())
        probe = (
            arm(self, hidden_states, coordinator)
            if len(blocks) == 1 and hasattr(blocks[0], "_cache_early_probe")
            else None
        )
        if probe is None:
            return original(self, hidden_states, *args, **kwargs)
        blocks[0]._cache_early_probe = probe
        try:
            return original(self, hidden_states, *args, **kwargs)
        finally:
            blocks[0]._cache_early_probe = None

    call_Fn_blocks._h3_early_decision = True
    cls.call_Fn_blocks = call_Fn_blocks
    return 1


def arm(
    cached_blocks, hidden_states: torch.Tensor, coordinator: GroupCoordinator
) -> DecisionProbe | None:
    """Before Cache-DiT runs its Fn block: a probe when this step can reach the similarity check in the residual form
    this module reproduces (Fn residual, no downsampling, no important-token condition)."""
    _pending[0] = None
    manager = cached_blocks.context_manager
    try:
        if manager.is_l1_diff_enabled() or manager.get_downsample_factor() != 1:
            return None
        if manager.get_important_condition_threshold() > 0.0:
            return None
        threshold = float(manager.get_residual_diff_threshold())
        t1 = manager.get_Fn_buffer(f"{cached_blocks.cache_prefix}_Fn_residual")
    except Exception:  # noqa: BLE001 - no buffer or context yet: the step keeps the default path
        return None
    if (
        threshold <= 0.0
        or t1 is None
        or t1.shape != hidden_states.shape
        or t1.dim() != 2
    ):
        return None
    # residual_sums reads the three [T, H] BF16 tensors flat.
    if t1.dtype != torch.bfloat16 or hidden_states.dtype != torch.bfloat16:
        return None
    if not (t1.is_contiguous() and hidden_states.is_contiguous()):
        return None
    probe = DecisionProbe(exchange_for(coordinator), t1, hidden_states, threshold)
    _pending[0] = probe
    return probe


def take(t1: torch.Tensor) -> DecisionProbe | None:
    """This step's probe for the similarity check comparing against t1, if the first block issued its exchange."""
    probe = _pending[0]
    _pending[0] = None
    if probe is None or probe.t1 is not t1 or not probe.complete:
        return None
    return probe
