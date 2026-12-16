# SPDX-License-Identifier: Apache-2.0
"""Cache-DiT early residual-diff decision for MiniMax-H3 over spark_rdma.

Only active for dynamic First-Block Cache (DBCache Fn = 1, residual_diff_threshold > 0,
and not a static steps_computation_mask). Static-mask requests skip both installation
and per-step probing completely.

On dynamic FBC steps under sequence parallelism (2/4/8 ranks), the first block's
token-FP8 FFN tail runs in two row batches: rows [0, first) and [first, T). Both
batches stay at or above the GB10 CuTe FP8 GEMM M floor (1024), so the block output
and handed prequant are bit-identical to the one-batch tail. A side stream forms FP32
sums of the BF16 residual elements (|BF16(t1 - BF16(output - input))| and |t1|) and
all-gathers them over a 2-float spark_rdma MeshExchange while the second batch runs.
Because all terms are non-negative, a first-batch partial diff already >= threshold
proves a cache miss in one exchange; otherwise a second exchange gathers the tail sum.
Sums (not means) stay exact for uneven RowPartition shards as well as uniform shards.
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

# Match gb10_cute_fp8._MIN_M (1024) and RowPartition 64-row alignment so both batches
# stay on the dyn64 CuTe FP8 GEMM kernel with no extra compilation or rounding change.
_MIN_BATCH_ROWS = 1024
_ROW_ALIGN = 64
_EXCHANGE_TIMEOUT_S = 120.0
_SUM_BLOCK = 2048
_SUM_ITERS = 16

_lock = threading.Lock()
_exchanges: dict[tuple[int, ...], tuple[int, _Exchange]] = {}
_pending: list[DecisionProbe | None] = [None]
_active_manager_ids: set[int] = set()
_wrapped_classes: dict[type, object] = {}


def first_batch_rows(rows: int) -> int | None:
    """First-batch row count for a shard of `rows`, or None below the GEMM M floor."""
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
    """Write [sum|t1 - t2| over rows [rows[0], rows[1]), sum|t1| if magnitude else 0] to result."""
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


def _fp32_ratio(numerator: torch.Tensor, magnitude: torch.Tensor) -> float:
    """Exact FP32 ratio matching torch.float32 tensor division in patched_similarity."""
    if float(magnitude.item()) <= 0.0:
        return math.inf
    return float((numerator / magnitude).item())


class _Slot:
    """Device buffers and pinned host results of one decision's two exchanges."""

    def __init__(self, device: torch.device) -> None:
        self.sums = [
            torch.zeros(2, dtype=torch.float32, device=device) for _ in range(2)
        ]
        self.host = [
            torch.zeros(2, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self.done: list[torch.cuda.Event | None] = [None, None]

    def reuse(self, exchange: _Exchange) -> _Slot:
        for index, event in enumerate(self.done):
            if event is not None:
                exchange.wait(event, f"exchange {index + 1} of an earlier decision")
        self.done = [None, None]
        return self


class _Exchange:
    """One per rank set: side stream, 2-float spark_rdma all-gather mesh, and two alternating slots."""

    def __init__(self, mesh, world: int, *, log: bool = False) -> None:
        self.world = world
        self.mesh = mesh
        self.log = log
        self.device = mesh.send().device
        self.stream = torch.cuda.Stream(self.device)
        self.slots = [_Slot(self.device) for _ in range(2)]
        self.turn = 0
        self.failed = False

    def _require_healthy(self) -> None:
        if self.failed:
            raise RuntimeError(
                "MiniMax H3 Cache-DiT early decision exchange previously failed"
            )

    def abort(self) -> None:
        """Fail the underlying mesh so pending stream waits release and peers are notified."""
        self.failed = True
        if hasattr(self.mesh, "fail"):
            try:
                self.mesh.fail()
            except Exception:  # noqa: BLE001
                pass

    def wait(self, event: torch.cuda.Event, what: str) -> None:
        """Host wait for one exchange's event, failing the mesh on timeout or transport error."""
        self._require_healthy()
        deadline = time.monotonic() + _EXCHANGE_TIMEOUT_S
        try:
            while not event.query():
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"MiniMax H3 Cache-DiT decision: {what} did not complete in {_EXCHANGE_TIMEOUT_S:.0f} s"
                    )
                time.sleep(0)
            if hasattr(self.mesh, "check"):
                self.mesh.check()
        except BaseException:
            self.abort()
            raise

    def slot(self) -> _Slot:
        self._require_healthy()
        slot = self.slots[self.turn]
        self.turn ^= 1
        return slot.reuse(self)

    def gather(self, slot: _Slot, index: int) -> None:
        """On self.stream (current): all-gather slot.sums[index], sum in rank order into pinned memory."""
        self._require_healthy()
        try:
            src = slot.sums[index]
            send_f32 = self.mesh.send().view(torch.float32)
            recv_f32 = self.mesh.recv().view(torch.float32).view(self.world, 2)
            # Async D2H (device -> pinned host) for both send and own recv row; avoids CUDA's
            # synchronous host stall on pinned-to-pinned (H2H) cudaMemcpyAsync in MeshExchange.exchange().
            send_f32.copy_(src, non_blocking=True)
            if hasattr(self.mesh, "post") and hasattr(self.mesh, "wait"):
                self.mesh.post(self.stream)
                recv_f32[self.mesh.rank].copy_(src, non_blocking=True)
                self.mesh.wait(self.stream)
            elif hasattr(self.mesh, "links") and hasattr(self.mesh, "rank"):
                if getattr(self.mesh, "_failed", False):
                    raise RuntimeError("MeshExchange has failed")
                for link in self.mesh.links.values():
                    link.post(0, self.stream)
                recv_f32[self.mesh.rank].copy_(src, non_blocking=True)
                for link in self.mesh.links.values():
                    link.wait(0, self.stream)
            else:
                self.mesh.exchange(self.stream)
            slot.host[index].copy_(recv_f32.sum(dim=0), non_blocking=True)
            done = torch.cuda.Event()
            done.record(self.stream)
            slot.done[index] = done
        except BaseException:
            self.abort()
            raise


def exchange_for(coordinator: GroupCoordinator) -> _Exchange:
    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.gb10_head_pipeline import (
        active_control_mesh,
    )

    ranks = tuple(coordinator.ranks)
    carrier = active_control_mesh(ranks)
    if carrier is not None:
        mesh_id = id(carrier._mesh)
        with _lock:
            cached = _exchanges.get(ranks)
            if cached is not None and cached[0] == mesh_id:
                return cached[1]
            try:
                exchange = _Exchange(
                    carrier,
                    coordinator.world_size,
                    log=coordinator.rank_in_group == 0,
                )
            except BaseException:
                try:
                    carrier.fail()
                except Exception:  # noqa: BLE001
                    pass
                raise
            _exchanges[ranks] = (mesh_id, exchange)
            logger.info(
                "MiniMax H3 Cache-DiT: early decision reusing head-pipeline SlottedMesh control slot (%d ranks)",
                exchange.world,
            )
            return exchange

    from sglang.multimodal_gen.runtime.distributed.spark_collectives import (
        small_all_gather_mesh,
    )

    with _lock:
        cached = _exchanges.get(ranks)
        if cached is not None and cached[0] == 0:
            return cached[1]
        mesh = small_all_gather_mesh(coordinator, 2)
        try:
            exchange = _Exchange(
                mesh, coordinator.world_size, log=coordinator.rank_in_group == 0
            )
        except BaseException:
            if hasattr(mesh, "fail"):
                try:
                    mesh.fail()
                except Exception:  # noqa: BLE001
                    pass
            raise
        _exchanges[ranks] = (0, exchange)
        logger.info(
            "MiniMax H3 Cache-DiT: early decision exchange over spark_rdma (%d ranks)",
            exchange.world,
        )
        return exchange


class DecisionProbe:
    """One step's residual-diff decision probe driven by block 0's two-batch FFN tail."""

    def __init__(
        self,
        exchange: _Exchange | None,
        t1: torch.Tensor,
        block_input: torch.Tensor,
        threshold: float,
        *,
        coordinator: GroupCoordinator | None = None,
    ) -> None:
        self.exchange = exchange
        self._coordinator = coordinator
        self.t1 = t1
        self.block_input = block_input
        self.threshold = threshold
        self.slot = exchange.slot() if exchange is not None else None
        self.first: tuple[int, torch.cuda.Event] | None = None
        self.complete = False

    def release_tensors(self) -> None:
        self.t1 = None
        self.block_input = None

    def first_rows_done(self, rows: torch.Tensor) -> None:
        if self.exchange is None:
            assert self._coordinator is not None
            self.exchange = exchange_for(self._coordinator)
            self.slot = self.exchange.slot()
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.exchange.device))
        self.first = (rows.shape[0], event)

    def all_rows_done(self, output: torch.Tensor) -> None:
        assert self.exchange is not None and self.slot is not None
        exchange, slot = self.exchange, self.slot
        assert self.first is not None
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
        if threshold != self.threshold:
            raise RuntimeError(
                f"Cache-DiT threshold changed within a step: {self.threshold} -> {threshold}"
            )
        exchange, slot = self.exchange, self.slot
        assert slot.done[0] is not None
        exchange.wait(slot.done[0], "the first exchange")
        partial_t = slot.host[0][0]
        magnitude_t = slot.host[0][1]
        partial_diff = _fp32_ratio(partial_t, magnitude_t)
        if not partial_diff < threshold:
            if exchange.log:
                logger.info(
                    "H3 Cache-DiT decision: miss proven by the first rows (partial diff %.5f)",
                    partial_diff,
                )
            return False, partial_diff
        with torch.cuda.stream(exchange.stream):
            exchange.gather(slot, 1)
        assert slot.done[1] is not None
        exchange.wait(slot.done[1], "the second exchange")
        diff = _fp32_ratio(partial_t + slot.host[1][0], magnitude_t)
        if exchange.log:
            logger.info(
                "H3 Cache-DiT decision: %s after all rows (diff %.5f, first-rows partial %.5f)",
                "hit" if diff < threshold else "miss",
                diff,
                partial_diff,
            )
        return diff < threshold, diff


def clear_pending() -> None:
    """Drop any pending probe so input/residual CUDA tensors are never retained across requests."""
    probe = _pending[0]
    _pending[0] = None
    if probe is not None:
        probe.release_tensors()


def install(context_manager, coordinator: GroupCoordinator) -> int:
    """Enable early decision for `context_manager` and wrap Cache-DiT block classes.

    The transport carrier is bound lazily on the first probed step so it reuses
    PreparedHeadPipeline's active SlottedMesh control slot (zero extra QPs or
    progress threads) rather than eagerly opening a second MeshExchange.
    """
    from cache_dit.caching.cache_blocks import pattern_3_4_5, pattern_base

    context_manager._sglang_h3_early_decision = True
    context_manager._sglang_h3_early_coordinator = coordinator
    with _lock:
        _active_manager_ids.add(id(context_manager))
        wrapped = sum(
            wrap_call_Fn_blocks(cls)
            for cls in (
                pattern_3_4_5.CachedBlocks_Pattern_3_4_5,
                pattern_base.CachedBlocks_Pattern_Base,
            )
        )
    return wrapped


def uninstall(context_manager) -> None:
    """Disable early decision for `context_manager`; restore Cache-DiT classes when none remain active."""
    clear_pending()
    if context_manager is not None:
        context_manager._sglang_h3_early_decision = False
        context_manager._sglang_h3_early_coordinator = None
    with _lock:
        if context_manager is not None:
            _active_manager_ids.discard(id(context_manager))
        if not _active_manager_ids:
            for cls, original in list(_wrapped_classes.items()):
                cls.call_Fn_blocks = original
                del _wrapped_classes[cls]


def wrap_call_Fn_blocks(cls, coordinator: GroupCoordinator | None = None) -> int:
    original = cls.__dict__.get("call_Fn_blocks")
    if original is None or getattr(original, "_h3_early_decision", False):
        return 0

    def call_Fn_blocks(self, hidden_states, *args, **kwargs):
        manager = getattr(self, "context_manager", None)
        if not getattr(manager, "_sglang_h3_early_decision", False):
            return original(self, hidden_states, *args, **kwargs)
        coord = getattr(manager, "_sglang_h3_early_coordinator", coordinator)
        blocks = list(self._Fn_blocks())
        probe = (
            arm(self, blocks[0], hidden_states, coord)
            if coord is not None
            and len(blocks) == 1
            and hasattr(blocks[0], "_cache_early_probe")
            else None
        )
        if probe is None:
            return original(self, hidden_states, *args, **kwargs)
        blocks[0]._cache_early_probe = probe
        try:
            return original(self, hidden_states, *args, **kwargs)
        except BaseException:
            if probe.exchange is not None:
                probe.exchange.abort()
            clear_pending()
            raise
        finally:
            blocks[0]._cache_early_probe = None
            if not probe.complete:
                clear_pending()

    call_Fn_blocks._h3_early_decision = True
    _wrapped_classes[cls] = original
    cls.call_Fn_blocks = call_Fn_blocks
    return 1


def _is_static_mask_context(manager) -> bool:
    """True when Cache-DiT uses a static steps_computation_mask (no dynamic residual diff)."""
    if not hasattr(manager, "is_steps_computation_mask_enabled"):
        return False
    if not manager.is_steps_computation_mask_enabled():
        return False
    return (
        hasattr(manager, "get_steps_computation_policy")
        and manager.get_steps_computation_policy() == "static"
    )


def _min_shard_rows(hidden_rows: int, coordinator: GroupCoordinator) -> int:
    """Minimum row count across all SP ranks so every rank makes the same batch-split decision."""
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_row_partition import (
        active_row_partition,
    )

    part = active_row_partition()
    if (
        part is not None
        and part.world == coordinator.world_size
        and part.rows(coordinator.rank_in_group) == hidden_rows
    ):
        return min(part.counts)
    return hidden_rows


def _is_guaranteed_compute_step(manager) -> bool:
    """True when Cache-DiT's can_cache() will return False before similarity() for this step.

    call_Fn_blocks runs before mark_step_begin(), so the step about to be evaluated has
    index `ctx.executed_steps` (before mark_step_begin increments it).
    """
    ctx = manager.get_context() if hasattr(manager, "get_context") else None
    if ctx is None:
        return False
    cc = getattr(ctx, "cache_config", None)
    if cc is not None and not getattr(cc, "enable_separate_cfg", False):
        executed = getattr(ctx, "executed_steps", None)
        num_steps = getattr(cc, "num_inference_steps", None)
        if isinstance(executed, int):
            next_step = executed % num_steps if num_steps else executed
            warmup_steps = getattr(ctx, "warmup_steps", None)
            if warmup_steps is not None and next_step in warmup_steps:
                return True
            mask = getattr(cc, "steps_computation_mask", None)
            if mask is not None and next_step < len(mask) and mask[next_step] == 1:
                return True
            max_cached = getattr(cc, "max_cached_steps", -1)
            cached_steps = getattr(ctx, "cached_steps", None)
            if (
                max_cached >= 0
                and cached_steps is not None
                and len(cached_steps) >= max_cached
            ):
                return True
            max_cont = getattr(cc, "max_continuous_cached_steps", -1)
            cont = getattr(ctx, "continuous_cached_steps", None)
            if max_cont >= 0 and isinstance(cont, int) and cont >= max_cont:
                return True
    return False


def arm(
    cached_blocks,
    block,
    hidden_states: torch.Tensor,
    coordinator: GroupCoordinator,
) -> DecisionProbe | None:
    """Arm an early-decision probe only for dynamic FBC steps over the SP group."""
    clear_pending()
    manager = cached_blocks.context_manager
    if not getattr(manager, "_sglang_h3_early_decision", False):
        return None
    if hasattr(manager, "get_context") and manager.get_context() is None:
        return None
    if _is_static_mask_context(manager) or _is_guaranteed_compute_step(manager):
        return None
    if manager.is_l1_diff_enabled() or manager.get_downsample_factor() != 1:
        return None
    if manager.get_important_condition_threshold() > 0.0:
        return None
    max_acc = (
        manager.max_accumulated_residual_diff_threshold()
        if hasattr(manager, "max_accumulated_residual_diff_threshold")
        else None
    )
    if max_acc is not None and max_acc > 0.0:
        return None
    if (
        getattr(manager, "_sglang_tp_sp_group", None) is not None
        or getattr(manager, "_sglang_tp_group", None) is not None
    ):
        return None
    sp_group = getattr(manager, "_sglang_sp_group", None)
    if sp_group not in (coordinator.device_group, coordinator.cpu_group):
        return None
    threshold = float(manager.get_residual_diff_threshold())
    if not (math.isfinite(threshold) and threshold > 0.0):
        return None
    t1 = manager.get_Fn_buffer(f"{cached_blocks.cache_prefix}_Fn_residual")
    if (
        t1 is None
        or t1.shape != hidden_states.shape
        or t1.dim() != 2
        or t1.dtype != torch.bfloat16
        or hidden_states.dtype != torch.bfloat16
        or not (t1.is_contiguous() and hidden_states.is_contiguous())
    ):
        return None
    if hasattr(block, "_can_early_decide") and not block._can_early_decide(hidden_states):
        return None
    if first_batch_rows(_min_shard_rows(hidden_states.shape[0], coordinator)) is None:
        return None
    # Defer transport binding until first_rows_done() (after block 0's attention has
    # constructed or replaced PreparedHeadPipeline's SlottedMesh for this step).
    probe = DecisionProbe(
        None, t1, hidden_states, threshold, coordinator=coordinator
    )
    _pending[0] = probe
    return probe


def take(t1: torch.Tensor) -> DecisionProbe | None:
    """Return this step's completed probe for `t1`, releasing pending tensor references."""
    probe = _pending[0]
    _pending[0] = None
    if probe is None:
        return None
    if probe.t1 is not t1 or not probe.complete:
        probe.release_tensors()
        return None
    probe.release_tensors()
    return probe
