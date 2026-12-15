# SPDX-License-Identifier: Apache-2.0
"""SM120 SubBlock/CAKE consumer of prepared Sage2 QKV operands.

FlashInfer's prepared Sage2 exchange supplies INT8 Q/K, FP8 V and scales.
Routing uses reconstructed quantized operands, so its selected blocks can
change relative to routing the original BF16 Q/K. This is an explicit
approximate path, including when layout/pooling fusion is disabled.
"""

from __future__ import annotations

import functools
import os
from functools import partial
from typing import TYPE_CHECKING

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
    SubBlockRouter,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    SubBlockSparseSchedule,
    _cached_block_sizes,
    _load_sm120_sage_ops,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

if TYPE_CHECKING:
    from flashinfer.comm.ulysses import UlyssesQKV

logger = init_logger(__name__)
BLOCK = 64


_GB10_CAPABILITY = (12, 1)


def _gb10_sage_fwd():
    """Return gb10_sage_cake_attn's entry point on GB10 (SM121) when installed, else None."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != _GB10_CAPABILITY
    ):
        return None
    try:
        from gb10_sage_cake_attn import bsa_attn_sm120_blk64_sage_fwd
    except ImportError as exc:
        if exc.name != "gb10_sage_cake_attn":
            logger.warning(
                "gb10_sage_cake_attn is present but does not load (%s); "
                "using FlashInfer's Sage attention",
                exc,
            )
        return None
    return bsa_attn_sm120_blk64_sage_fwd


@functools.lru_cache(maxsize=1)
def load_bsa_attn_sm120_blk64_sage_fwd():
    """SM120 Sage 64-block sparse attention entry point: gb10_sage_cake_attn on GB10
    when installed, otherwise FlashInfer's."""
    kernel = _gb10_sage_fwd()
    if kernel is not None:
        logger.info("Sage sparse attention: gb10_sage_cake_attn")
        return kernel
    logger.info("Sage sparse attention: FlashInfer")
    return _load_sm120_sage_ops()[1]


def _dequantize_for_routing(
    q_int8: torch.Tensor, k_int8: torch.Tensor, k_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference quantized-operand estimator for the fused pooling path.

    Apply K's per-64-token scale after rounding both factors to BF16. Q scales
    and the centered K channel mean are omitted. This approximation can change
    SubBlock's pooled scores and top-k relative to original BF16 routing.
    """
    q_bf16 = q_int8.to(torch.bfloat16)
    seq_len = k_int8.shape[2]
    tiles = -(-seq_len // BLOCK)
    per_token = (
        k_scale[:, :, :tiles]
        .to(torch.bfloat16)
        .repeat_interleave(BLOCK, dim=-1)[:, :, :seq_len]
    )
    k_bf16 = k_int8.to(torch.bfloat16) * per_token.unsqueeze(-1)
    return (q_bf16, k_bf16)


class PreparedSubBlockSageAttention:
    """Route and consume prepared INT8/FP8 operands without requantization.

    Supports both sparse SubBlock steps and dense CAKE fallback (when the
    optional ``sageattention`` package is unavailable for dense warmup steps).
    """

    def __init__(
        self,
        schedule: SubBlockSparseSchedule,
        query_block_mask=None,
        *,
        dense: bool = False,
    ):
        self.schedule = schedule
        self.query_block_mask = None if dense else query_block_mask
        self.dense = dense
        self.router = SubBlockRouter(n_k=schedule.n_k, n_q=schedule.n_q)

    def __call__(self, operands: UlyssesQKV, *, softmax_scale: float) -> torch.Tensor:
        if operands.layout != "sage2_sm89_sm120":
            raise ValueError("SM120 SubBlock CAKE requires sage2_sm89_sm120 operands")
        q_int8, k_int8, v_fp8 = operands.q, operands.k, operands.v
        q_scale, k_scale, v_scale = (
            operands.q_scale,
            operands.k_scale,
            operands.v_scale,
        )
        used_sequence = operands.used_sequence
        global_sequence = operands.logical_sequence
        output_dtype = operands.input_dtype
        from sglang.multimodal_gen.runtime.distributed.spark_collectives import (
            nccl_free,
            spark_output_buffer,
        )

        if q_int8.is_cuda and nccl_free():
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_sp_group,
            )

            out = spark_output_buffer(
                get_sp_group().ulysses_group, tuple(q_int8.shape), output_dtype
            )
        else:
            out = torch.empty_like(q_int8, dtype=output_dtype)
        fused = (
            q_int8.is_cuda
            and os.environ.get("SGLANG_DIFFUSION_H3_SAGE_FUSED_PREPOST", "1") != "0"
        )
        if fused:
            from .cake_prepost_kernels import (
                mixed_row_indices,
                pack_cake_operands,
                route_prequantized,
                write_cake_output,
            )

            q_bhsd, k_bhsd, v_bhds, qs, ks = pack_cake_operands(
                q_int8, k_int8, v_fp8, q_scale, k_scale, used_sequence
            )
        else:
            q_bhsd = q_int8[:, :used_sequence].transpose(1, 2).contiguous()
            k_bhsd = k_int8[:, :used_sequence].transpose(1, 2).contiguous()
            v_slots = (used_sequence + BLOCK - 1) // BLOCK * BLOCK
            v_bhds = v_fp8[..., :v_slots].transpose(1, 2).contiguous()
            qs = q_scale[:, :, : (used_sequence + 127) // 128 * 4].contiguous()
            ks = k_scale[:, :, : (used_sequence + BLOCK - 1) // BLOCK].contiguous()
        batch, heads = q_bhsd.shape[:2]
        num_blocks = (used_sequence + BLOCK - 1) // BLOCK
        if self.dense:
            index = (
                torch.arange(num_blocks, device=q_bhsd.device, dtype=torch.int32)
                .view(1, 1, 1, num_blocks)
                .expand(batch, heads, num_blocks, num_blocks)
                .contiguous()
            )
            topk = num_blocks
            logger.info_once(
                f"Prepared Sage CAKE dense active: S={used_sequence} heads={heads} "
                f"blocks={num_blocks}"
            )
        elif fused:
            index, topk = route_prequantized(
                q_int8,
                k_int8,
                k_scale,
                used_sequence,
                self.schedule.n_q,
                self.schedule.n_k,
                self.schedule.sparsity,
                softmax_scale,
            )
            logger.info_once(
                f"Prepared Sage SubBlock active: S={used_sequence} heads={heads} "
                f"keeping {topk}/{num_blocks} key blocks per sparse query block"
            )
        else:
            q_route, k_route = _dequantize_for_routing(q_bhsd, k_bhsd, ks)
            plan = self.router.route(
                q_route.transpose(1, 2),
                k_route.transpose(1, 2),
                sparsity=self.schedule.sparsity,
                softmax_scale=softmax_scale,
            )
            index, topk = plan.index, plan.topk
            logger.info_once(
                f"Prepared Sage SubBlock active: S={used_sequence} heads={heads} "
                f"keeping {topk}/{num_blocks} key blocks per sparse query block"
            )
        block_counts = None
        if self.query_block_mask is not None:
            if fused:
                index, block_counts = mixed_row_indices(
                    index, self.query_block_mask, num_blocks
                )
            else:
                mask = self.query_block_mask.to(
                    device=q_bhsd.device, dtype=torch.bool
                ).view(-1)
                if mask.numel() != num_blocks:
                    raise ValueError(
                        "H3 sparse query-block mask does not match the live sequence"
                    )
                dense = (
                    torch.arange(num_blocks, device=q_bhsd.device, dtype=torch.int32)
                    .view(1, 1, 1, -1)
                    .expand(batch, heads, num_blocks, -1)
                    .clone()
                )
                dense[..., :topk] = torch.where(
                    mask.view(1, 1, -1, 1), index, dense[..., :topk]
                )
                block_counts = (
                    torch.where(mask.view(1, 1, -1), topk, num_blocks)
                    .expand(batch, heads, num_blocks)
                    .to(torch.int32)
                    .contiguous()
                )
                index = dense
            topk = num_blocks
        attn = load_bsa_attn_sm120_blk64_sage_fwd()(
            q_bhsd,
            k_bhsd,
            v_bhds,
            qs,
            ks,
            v_scale,
            index,
            topk,
            block_sizes=_cached_block_sizes(used_sequence, q_bhsd.device),
            q2k_block_nums=block_counts,
            softmax_scale=softmax_scale,
            out=torch.empty_like(q_bhsd, dtype=torch.bfloat16),
            uniform_block_count=block_counts is None,
            contiguous_block_indices=False,
            backend="cake",
        )
        if fused:
            write_cake_output(attn, out, used_sequence, global_sequence)
        else:
            if used_sequence != global_sequence:
                out.zero_()
            out[:, :used_sequence] = attn.transpose(1, 2).to(output_dtype)
        return out


_HEAD_PIPELINE_FORWARD = None
_HEAD_PIPELINE_CHECKED = False
_HEAD_PIPELINE_GROUP_VOTE: dict[int, bool] = {}


def _load_head_pipeline_forward():
    global _HEAD_PIPELINE_FORWARD, _HEAD_PIPELINE_CHECKED
    if not _HEAD_PIPELINE_CHECKED:
        _HEAD_PIPELINE_CHECKED = True
        try:
            from spark_rdma import SlottedMesh  # noqa: F401
            from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.gb10_head_pipeline import (
                forward as rdma_forward,
            )

            _HEAD_PIPELINE_FORWARD = rdma_forward
        except ImportError:
            _HEAD_PIPELINE_FORWARD = None
    return _HEAD_PIPELINE_FORWARD


def _group_supports_head_pipeline(group) -> bool:
    key = id(group)
    cached = _HEAD_PIPELINE_GROUP_VOTE.get(key)
    if cached is not None:
        return cached
    local = _load_head_pipeline_forward() is not None
    if group is None or not torch.distributed.is_initialized():
        _HEAD_PIPELINE_GROUP_VOTE[key] = local
        return local
    flag = torch.tensor([1 if local else 0], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN, group=group)
    agreed = bool(int(flag.item()) == 1)
    _HEAD_PIPELINE_GROUP_VOTE[key] = agreed
    return agreed


def _try_head_pipeline_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    group,
    used: int,
    world: int,
    impl,
    query_block_mask: torch.Tensor | None,
    run_dense: bool,
    transport,
    qknorm_rope=None,
    return_token_fp8: bool = False,
    partition=None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None:
    if (
        transport is not None
        or not query.is_cuda
        or query.dtype != torch.bfloat16
        or query.ndim != 3
        or query.shape[2] != 128
        or world not in (2, 4, 8)
        or query.shape[1] % world != 0
    ):
        return None
    from sglang.multimodal_gen.runtime.distributed.spark_collectives import nccl_free

    if not nccl_free():
        return None
    if not _group_supports_head_pipeline(group):
        return None
    rdma_forward = _load_head_pipeline_forward()
    if rdma_forward is None:
        return None
    result = rdma_forward(
        query,
        key,
        value,
        used=used,
        softmax_scale=impl.softmax_scale,
        mask=None if run_dense else query_block_mask,
        layer_enabled=impl.layer_enabled,
        schedule=impl.schedule,
        routed=not run_dense,
        qknorm_rope=qknorm_rope,
        return_token_fp8=return_token_fp8,
        partition=partition,
    )
    logger.info_once(
        "MiniMax H3 prepared Sage QKV + GB10 BF16 head-group RDMA overlap (%s) active",
        "dense" if run_dense else "SSA",
    )
    return result


def prepared_subblock_sage_attention_forward(
    query,
    key,
    value,
    *,
    impl,
    cu_seqlens_host,
    max_seqlen,
    ulysses_active,
    ring_active,
    query_block_mask=None,
    transport=None,
    qknorm_rope=None,
    return_token_fp8: bool = False,
):
    """Return rank-local output, or decline before prepared QKV exchange.

    SM120/SM121 Sage DiT warmup/skipped steps use dense SageAttention when
    installed, or dense CAKE over the same prepared FlashInfer Sage2 exchange
    when ``sageattention`` is not installed; admitted sparse steps use the
    SubBlock/CAKE consumer. Once prepare/scatter starts, errors propagate.
    """
    if not impl.schedule.quantize_before_a2a:
        return None
    run_dense = (
        not impl.layer_enabled
        or not impl._step_enabled()
        or max_seqlen < impl.schedule.min_seq_len
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3_row_partition import (
        active_row_partition,
    )

    row_partition = active_row_partition()
    non_uniform = row_partition is not None and not row_partition.uniform()
    if run_dense:
        dense_impl = getattr(impl, "dense_impl", None)
        if not getattr(dense_impl, "quantize_before_a2a", False):
            return None
        if not non_uniform:
            from sglang.multimodal_gen.runtime.layers.attention.backends.prepared_sage_attn import (
                _load_prepared_dense_sage_kernel,
                prepared_dense_sage_attention_forward,
            )

            # Keep dense collective selection identical whether qknorm_rope is fused or not:
            # if prepared_dense_sage_attention_forward's kernel is installed, decline before
            # touching q/k/v so every rank enters the same dense collective.
            if qknorm_rope is not None:
                try:
                    _load_prepared_dense_sage_kernel()
                except ImportError:
                    pass
                else:
                    return None
            else:
                try:
                    return prepared_dense_sage_attention_forward(
                        query,
                        key,
                        value,
                        impl=dense_impl,
                        cu_seqlens_host=cu_seqlens_host,
                        max_seqlen=max_seqlen,
                        ulysses_active=ulysses_active,
                        ring_active=ring_active,
                        transport=transport,
                    )
                except ImportError:
                    pass
    from sglang.multimodal_gen.runtime.distributed import sage_ulysses
    from sglang.multimodal_gen.runtime.distributed.sage_ulysses_route import (
        resolve_prepared_sage_route,
    )

    decision, group = resolve_prepared_sage_route(
        query,
        key,
        value,
        cu_seqlens_host=cu_seqlens_host,
        max_seqlen=max_seqlen,
        ulysses_active=ulysses_active,
        ring_active=ring_active,
        transport=transport,
        total_rows=row_partition.total if row_partition is not None else None,
    )
    if not decision.enabled:
        if non_uniform:
            raise ValueError(
                f"non-uniform RowPartition requires GB10 head-group RDMA pipeline: {decision.reason}"
            )
        logger.info_once(
            f"Prepared Sage QKV declined before exchange: {decision.reason}"
        )
        return None
    used = cu_seqlens_host[1]
    blocks = (used + BLOCK - 1) // BLOCK
    world = (
        row_partition.world
        if row_partition is not None
        else cu_seqlens_host[2] // query.shape[0]
    )
    if not run_dense:
        if (query.shape[1] // world) * blocks * blocks > 2**29:
            logger.info_once(
                "Prepared SubBlock Sage declined: routing metadata exceeds per-call limit"
            )
            return None
        if (
            query_block_mask is None
            or query_block_mask.numel() != (used + BLOCK - 1) // BLOCK
        ):
            raise ValueError(
                "H3 prepared Sage QKV requires the live sparse query-block mask"
            )
    pipelined = _try_head_pipeline_forward(
        query,
        key,
        value,
        group=group,
        used=used,
        world=world,
        impl=impl,
        query_block_mask=query_block_mask,
        run_dense=run_dense,
        transport=transport,
        qknorm_rope=qknorm_rope,
        return_token_fp8=return_token_fp8,
        partition=row_partition,
    )
    if pipelined is not None:
        return pipelined
    if non_uniform:
        raise ValueError(
            "non-uniform MiniMax-H3 RowPartition is only supported on the GB10 head-group RDMA pipeline"
        )
    if qknorm_rope is not None:
        return None
    attention = partial(
        PreparedSubBlockSageAttention(
            impl.schedule, query_block_mask, dense=run_dense
        ),
        softmax_scale=impl.softmax_scale,
    )
    result = sage_ulysses.prepared_sage_ulysses_forward(
        query,
        key,
        value,
        group=group,
        used_sequence=used,
        attention=attention,
        transport=transport,
    )
    logger.info_once(
        "MiniMax H3 prepared Sage QKV + CAKE %s active: input a2a=nccl",
        "dense" if run_dense else "SSA",
    )
    return result
