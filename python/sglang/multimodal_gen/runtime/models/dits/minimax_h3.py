# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 packed-token DiT.

Native SGLang implementation of the MiniMax H3 audio-video DiT. The forward
contract accepts packed inference keyword arguments and returns packed logits.
"""

from __future__ import annotations

import itertools
import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from sglang.kernels.ops.activation.activation import (
    silu_and_mul_with_activation_rounding,
    silu_and_mul_with_activation_rounding_,
)
from sglang.kernels.ops.diffusion import (
    MINIMAX_H3_NORM_MODULATE,
    can_use_fused_inplace_qknorm_rope,
    can_use_mxfp8_swizzled,
    can_use_rmsnorm_indexed_scale_shift,
    can_use_silu_mul_mxfp8,
    fused_inplace_qknorm_rope,
    fused_qknorm_rope_out_of_place,
    indexed_gate_bf16,
    indexed_gate_bf16_,
    indexed_gate_fp32,
    indexed_gate_fp32_,
    indexed_scale_shift_bf16_,
    indexed_scale_shift_fp32_,
    indexed_scale_shift_mxfp8_,
    rmsnorm_indexed_scale_shift,
    silu_mul_mxfp8,
)
from sglang.kernels.ops.layernorm.norm import fused_inplace_qknorm
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MINIMAX_H3_ADALN_MODALITY_NUM,
    MiniMaxH3DiTArchConfig,
    MiniMaxH3DiTConfig,
    minimax_h3_adaln_options,
    minimax_h3_packed_sequence_alignment,
)
from sglang.multimodal_gen.configs.models.fsdp import is_block
from sglang.multimodal_gen.runtime.cache.spectrum import (
    SpectrumMixin,
    blend_h3_spectrum_prediction,
    local_target_hidden,
    target_audio_video_span,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_tp_world_size,
    tensor_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_ctx,
    get_ulysses_ctx,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionRequirements,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.video_sparse_attn_h3 import (
    vsa_h3_fold_gate,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    claim_deferred_component_attn_backend,
    get_attn_backend,
    get_component_forced_attn_backend,
    get_global_forced_attn_backend,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
)
from sglang.multimodal_gen.runtime.layers.usp import _ring_attention_varlen
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
    MINIMAX_H3_ADALN_MAX_PLAN_WIDTH,
    MiniMaxH3AdalnCache,
    MiniMaxH3AdalnEntryCache,
    adaln_sidecar_format,
    native_adaln_weight_files,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_adaln_cache import (
    _plan_key as _adaln_plan_key,
)
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_vdn_attention import (
    MiniMaxH3VDNHybridAttention,
)
from sglang.multimodal_gen.runtime.models.parameter import BlockQuantScaleParameter
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)

logger = init_logger(__name__)

_ARCH_DEFAULTS = MiniMaxH3DiTArchConfig()

_NON_LORA_DELTA_SUFFIXES = (".diff", ".diff_b", ".set_weight")


def _reject_non_lora_delta_tensors(adapter: dict[str, torch.Tensor]) -> None:
    offending = sorted(key for key in adapter if key.endswith(_NON_LORA_DELTA_SUFFIXES))
    if offending:
        raise ValueError(
            f"LoRA adapter carries {len(offending)} non-LoRA tensors "
            f"(.diff/.diff_b/.set_weight, e.g. {offending[0]}) that no MiniMax-H3 "
            "LoRA mapping rule applies; serve a checkpoint with them merged instead."
        )


# DO NOT CHANGE, MILES-D IS USING: miles_diffusion keeps a clone in
# miles/backends/fsdp_utils/models/diffusers/h3/weight_bridge.py; change both together.
# TODO(rockdu): load weights and update weights in one format so the clone can go.
def _diffusers_h3_checkpoint(
    iterator: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Map Diffusers H3 names/layout to the fused native checkpoint layout."""
    mapping = get_param_names_mapping(_ARCH_DEFAULTS.param_names_mapping)
    pending: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)

    for source_name, tensor in iterator:
        target_name, merge_index, merge_count = mapping(source_name)

        # Diffusers SwiGLU stores [value, gate]; the native fused MLP consumes
        # [gate, value]. Packed GPTQ tensors carry output channels on dim 1.
        if ".ff.net.0.proj." in source_name:
            output_dim = (
                1 if source_name.endswith((".qweight", ".qzeros", ".scales")) else 0
            )
            value, gate = tensor.chunk(2, dim=output_dim)
            tensor = torch.cat((gate, value), dim=output_dim)

        if merge_index is None:
            yield target_name, tensor
            continue

        assert merge_count is not None
        pending[target_name][merge_index] = tensor
        if len(pending[target_name]) != merge_count:
            continue

        merge_dim = 1 if target_name.endswith((".qweight", ".qzeros", ".scales")) else 0
        yield (
            target_name,
            torch.cat(
                [pending[target_name][index] for index in range(merge_count)],
                dim=merge_dim,
            ),
        )
        del pending[target_name]

    if pending:
        incomplete = ", ".join(sorted(pending))
        raise ValueError(f"Incomplete Diffusers H3 fused parameters: {incomplete}")


_BF16_DTYPE = torch.bfloat16
_FP32_DTYPE = torch.float32
_MPS_MLP_TOKEN_CHUNK_SIZE = 128
# keep MPS activation chunks below the allocator high-watermark; CUDA keeps
# its fused full-sequence projection
_MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE = 128
_MPS_ATTENTION_QUERY_TOKEN_CHUNK_SIZE = 128

_MPS_EMBED_WEIGHT_PREFIXES = (
    "condition_proj",
    "video_patch_proj",
    "audio_patch_proj",
    "time_embedder",
    "token_refiner.final_norm",
)

_MINIMAX_H3_FP32_PARAM_NAMES_IN_MODEL_ORDER = (
    "video_patch_proj.weight",
    "video_patch_proj.bias",
    "audio_patch_proj.weight",
    "audio_patch_proj.bias",
    "time_embedder.proj_in.weight",
    "time_embedder.proj_in.bias",
    "time_embedder.proj_out.weight",
    "time_embedder.proj_out.bias",
    "final_layer.video_out.weight",
    "final_layer.video_out.bias",
    "final_layer.audio_out.weight",
    "final_layer.audio_out.bias",
)
MINIMAX_H3_FP32_PARAM_NAMES = frozenset(_MINIMAX_H3_FP32_PARAM_NAMES_IN_MODEL_ORDER)
MINIMAX_H3_FP32_BUFFER_NAMES = frozenset({"rope.inv_freq"})


def _required_kwarg(kwargs: dict[str, Any], key: str) -> Any:
    if key not in kwargs or kwargs[key] is None:
        raise ValueError(f"MiniMaxH3DiTModel.forward requires kwarg {key!r}")
    return kwargs[key]


# The exhaustive keyword contract of MiniMaxH3DiTModel.forward. Anything not
# listed here is rejected with a TypeError before any tensor work starts.
_FORWARD_SUPPORTED_KWARGS = frozenset(
    {
        "x",
        "audio_x",
        "img_position_ids",
        "rope_cache",
        "unique_timesteps",
        "adaln_cache_slot",
        "inverse_indices",
        "update_mask",
        "update_audio_mask",
        "token_tags",
        "block_token_tags",
        "block_combined_indices",
        "subblock_sparse_query_block_mask",
        "skip_mask_out_condition",
        "prompt_embeds",
        "refined_prompt_embeds_length",
        "img_pos_info",
        "audio_pos_info",
        "text_pos_info",
        "img_pos_for_infer_output_info",
        "local_embedding_layout",
        "packed_seq_params",
        "refiner_packed_seq_params",
    }
)


def _reorder_grouped_qkv_to_qkv(
    weight: torch.Tensor,
    *,
    num_query_groups: int,
    heads_per_group: int,
    head_dim: int,
) -> torch.Tensor:
    per_group = (heads_per_group + 2) * head_dim
    expected_out = num_query_groups * per_group
    if weight.shape[0] != expected_out:
        raise ValueError(
            "qkv weight has incompatible output dim for grouped checkpoint layout: "
            f"got {tuple(weight.shape)}, expected first dim {expected_out}."
        )

    rest_shape = weight.shape[1:]
    grouped = weight.reshape(num_query_groups, per_group, *rest_shape)
    q, k, v = torch.split(
        grouped,
        [heads_per_group * head_dim, head_dim, head_dim],
        dim=1,
    )
    return torch.cat(
        [
            q.reshape(num_query_groups * heads_per_group * head_dim, *rest_shape),
            k.reshape(num_query_groups * head_dim, *rest_shape),
            v.reshape(num_query_groups * head_dim, *rest_shape),
        ],
        dim=0,
    )


def _install_qkv_row_reorder(
    param: torch.Tensor,
    reorder: Callable[[torch.Tensor], torch.Tensor],
    qkv_rows: int,
) -> None:
    """Reorder a per-output-row qkv parameter the same way its rows are reordered.

    Applied to quantization metadata rather than the weight itself. Anything whose
    leading dim is not the checkpoint's qkv row count is passed through: per-tensor
    scales are scalars, and a swizzled block-scale layout is not row-indexed.
    """

    def _maybe_reorder(loaded_weight: torch.Tensor) -> torch.Tensor:
        if loaded_weight.dim() >= 2 and loaded_weight.shape[0] == qkv_rows:
            return reorder(loaded_weight)
        return loaded_weight

    base_loader = (
        param._weight_loader
        if hasattr(param, "_weight_loader")
        else param.weight_loader
    )

    def _weight_loader(p: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        base_loader(p, _maybe_reorder(loaded_weight))

    if hasattr(param, "_weight_loader"):
        param._weight_loader = _weight_loader
    else:
        param.weight_loader = _weight_loader
    param.rank_local_weight_transform = _maybe_reorder


def _qkv_scale_block_rows(qkv_proj: nn.Module, head_dim: int) -> int:
    """Weight rows covered by one row of the qkv projection's scale.

    Per-channel and NVFP4 scales hold one row per weight row and report 1. A
    block-FP8 scale holds one row per weight_block_size[0] weight rows, so the
    qkv row permutation has to count its rows in blocks instead. Only whole
    scale rows can move, so a block spanning two heads' q/k/v rows cannot be
    repaired by a permutation and is rejected rather than silently mis-scaled.
    """
    quant_config = getattr(
        getattr(qkv_proj, "quant_method", None), "quant_config", None
    )
    block_size = getattr(quant_config, "weight_block_size", None)
    if not block_size:
        return 1
    block_rows = block_size[0]
    if head_dim % block_rows:
        raise ValueError(
            "block-quantized qkv needs a block size that divides the head dim: "
            f"head_dim={head_dim}, weight_block_size={block_size}."
        )
    return block_rows


def _copy_grouped_qkv_tp_shard(
    param: torch.Tensor,
    loaded_weight: torch.Tensor,
    *,
    num_query_groups: int,
    head_dim: int,
    tp_rank: int,
    tp_size: int,
) -> bool:
    """Copy a dense MHA checkpoint directly into its TP-local Q/K/V rows."""
    if (
        tp_size <= 0
        or not 0 <= tp_rank < tp_size
        or num_query_groups % tp_size
        or getattr(param, "output_dim", None) != 0
        or getattr(param, "is_sharded_weight", False)
        or getattr(param, "packed_dim", None) is not None
        or param.dtype != loaded_weight.dtype
        or param.dtype not in (_BF16_DTYPE, torch.float8_e4m3fn)
        or not param.is_contiguous()
        or not loaded_weight.is_contiguous()
    ):
        return False

    expected_rows = num_query_groups * 3 * head_dim
    local_groups = num_query_groups // tp_size
    rest_shape = loaded_weight.shape[1:]
    if loaded_weight.shape[0] != expected_rows or tuple(param.shape) != (
        3 * local_groups * head_dim,
        *rest_shape,
    ):
        return False

    grouped = loaded_weight.view(num_query_groups, 3, head_dim, *rest_shape)
    grouped = grouped.narrow(0, tp_rank * local_groups, local_groups)
    target = param.data.view(3, local_groups, head_dim, *rest_shape)
    for index in range(3):
        target[index].copy_(grouped[:, index])
    return True


def _norm(size: int, *, eps: float, dtype: torch.dtype = _BF16_DTYPE) -> nn.RMSNorm:
    # RMSNorm uses fp32 accumulation with bf16 inputs and outputs.
    # torch.nn.RMSNorm upcasts reduced-precision inputs for the variance
    # reduction, matching that accumulation semantic.
    return nn.RMSNorm(size, eps=eps, dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _modulate_rmsnorm_scale_shift(
    x: torch.Tensor,
    norm: nn.RMSNorm,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
    fused: bool = False,
) -> torch.Tensor:
    """RMSNorm + indexed AdaLN.

    The reference chain rounds after the norm and after every modulation op.
    ``fused`` (quality lossless / high) runs one fp32 pass with one rounding,
    which moves the denoising trajectory at rounding level.
    """
    if (
        fused
        and x.dtype == dtype == _BF16_DTYPE
        and norm.weight is not None
        and can_use_rmsnorm_indexed_scale_shift(x, norm.weight, shift, scale, indices)
    ):
        eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
        return rmsnorm_indexed_scale_shift(x, norm.weight, shift, scale, indices, eps)
    return _modulate_scale_shift(norm(x), shift, scale, indices, dtype=dtype)


def _accepts_mxfp8_input(linear: nn.Module) -> bool:
    return (
        isinstance(linear, LinearBase)
        and linear.quant_method is not None
        and linear.quant_method.accepts_mxfp8_input(linear)
    )



# The GB10 delivery (SGLANG_H3_GB10_DELIVERY=1) carries the Ulysses exchange of its Sage attention over the Spark RDMA
# head-group pipeline (ulysses_head_pipeline.hq_sage), which returns the out_proj operand (e4m3h) itself.
_GB10_DELIVERY = os.environ.get("SGLANG_H3_GB10_DELIVERY") == "1"
_SPARK_RDMA_ATTENTION = _GB10_DELIVERY
# Spark RDMA host pool placed at start-up, over what one request at the declared maximum sequence takes: room for what
# the exact sizes leave out (a gather of another per-rank size, a transport rebuilt in place) without a second placement.
_SPARK_HOST_POOL_MARGIN = 0.10


def spark_host_pool_reservation(server_args, sp_group, decode_group) -> int:
    """Host-pool bytes (ulysses_head_pipeline.spark_rdma.host_pool) to place at start-up, before any weight is read:
    what one request at the declared maximum sequence (minimax_h3_ulysses_max_seq_len, the declaration that also sizes
    the flashinfer-pcie route) takes -- its Ulysses attention exchange, the per-forward SP logits gather, the VAE tile
    gathers at their bound -- plus the gather groups' slice communicators, with _SPARK_HOST_POOL_MARGIN on top. The
    denoising stage still checks each request before its inference and places the rest if one needs more."""
    from sglang.multimodal_gen.runtime.distributed.spark_collectives import (
        pinned_need,
    )

    arch = server_args.pipeline_config.dit_config.arch_config
    ulysses_world, _ = get_ulysses_ctx()
    ring_world, _ = get_ring_ctx()
    rows = -(-int(server_args.minimax_h3_ulysses_max_seq_len) // (ulysses_world * ring_world))
    need = 0
    if _SPARK_RDMA_ATTENTION and ulysses_world > 1 and ring_world == 1:
        from ulysses_head_pipeline.hq_sage import runtime as rdma_runtime

        heads = arch.num_attention_heads // get_tp_world_size()
        # The delivery's out_proj takes the head-scaled E4M3 operand (MiniMaxH3Attention._out_proj_takes_head_scaled).
        need += rdma_runtime.pinned_bytes(
            ulysses_world, (rows, heads, arch.attention_head_dim), output="e4m3h"
        )
    columns = arch.latents_dim * math.prod(arch.patch_size) + arch.audio_latents_dim
    logits = rows * columns * torch.finfo(torch.float32).bits // 8
    need += pinned_need([(sp_group, [logits]), (decode_group, [None])])
    return int(need * (1 + _SPARK_HOST_POOL_MARGIN))


# (cos_sin_cache, positions, cos [rows, 48], sin [rows, 48]) of the last request: one H3 request shares one rope cache
# across layers and steps. Held by identity, not address: a later request's cache can reuse the freed memory.
_NORM_ROPE_TABLES: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None


def _norm_rope_tables(rope_cache: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """The QKV epilogue's FP32 cos / sin [rows, 48] for this rope cache (rotate-half over the first 96 head dims)."""
    global _NORM_ROPE_TABLES
    cos_sin_cache, positions = rope_cache
    cached = _NORM_ROPE_TABLES
    if cached is None or cached[0] is not cos_sin_cache or cached[1] is not positions:
        rows = cos_sin_cache.index_select(0, positions).float()
        half = rows.shape[-1] // 2
        cached = (cos_sin_cache, positions, rows[:, :half].contiguous(), rows[:, half:].contiguous())
        _NORM_ROPE_TABLES = cached
    return cached[2], cached[3]


def _accepts_token_fp8_input(linear: nn.Module) -> bool:
    """The producers of a dynamic per-token FP8 linear's input (fused norm + AdaLN for qkv and fc1, rounded SwiGLU
    for fc2) emit (e4m3 rows, fp32 row scales) themselves, byte-identical to the separate per-token quantizer they
    replace (kernels/ops/quantization/token_fp8_fused.py, test_token_fp8_fusion.py)."""
    return (
        isinstance(linear, LinearBase)
        and linear.quant_method is not None
        and getattr(linear, "tp_size", 1) == 1
        and linear.quant_method.accepts_token_fp8_input(linear)
    )


def _modulate_rmsnorm_token_fp8(
    x: torch.Tensor,
    norm: nn.Module,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    keep_bf16: bool,
) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]] | None:
    """The fused (one-rounding) RMSNorm + indexed AdaLN of _modulate_rmsnorm_scale_shift, quantized per token in the
    same pass: (bf16 rows or None, (e4m3 rows, fp32 row scales)); None where that fused kernel would not run."""
    from sglang.kernels.ops.quantization.token_fp8_fused import (
        can_use_rmsnorm_indexed_scale_shift_fp8,
        rmsnorm_indexed_scale_shift_fp8,
    )

    if (
        x.dtype != _BF16_DTYPE
        or norm.weight is None
        or not can_use_rmsnorm_indexed_scale_shift_fp8(x, norm.weight, shift, scale, indices)
    ):
        return None
    eps = norm.eps if norm.eps is not None else torch.finfo(x.dtype).eps
    y, q, s = rmsnorm_indexed_scale_shift_fp8(x, norm.weight, shift, scale, indices, eps, keep_bf16=keep_bf16)
    return y, (q, s)


def _fc1_tensor_key(tensor: torch.Tensor) -> tuple[int, int]:
    return tensor.data_ptr(), tensor._version


def _fc1_rows_reordered(fc1: nn.Module) -> bool:
    """fc1's weight and weight-scale rows are in swiglu_interleave_order: reordered by _fc1_swiglu_token_fp8 and not
    written since (a reload, a layerwise-offload restore or any other in-place write brings back the checkpoint order
    and changes the tensor's address or version)."""
    keys = getattr(fc1, "_sgl_swiglu_keys", None)
    return keys is not None and keys == (_fc1_tensor_key(fc1.weight), _fc1_tensor_key(fc1.weight_scale))


def _fc1_checkpoint_order(hidden: torch.Tensor) -> torch.Tensor:
    """A plain fc1 output computed with interleaved rows, back in [gate | up] column order."""
    from sglang.kernels.ops.gemm import gb10_cute_fp8 as g

    rows = hidden.shape[0]
    blocks = hidden.view(rows, -1, 2, g.SWIGLU_BLOCK)
    return torch.cat([blocks[:, :, 0].reshape(rows, -1), blocks[:, :, 1].reshape(rows, -1)], dim=1)


def _fc1_swiglu_token_fp8(
    fc1: nn.Module, x: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """silu_mul_fp8(fc1(x)) for token-FP8 x through fc1's SwiGLU-epilogue GEMM: (e4m3 rows, fp32 row scales), same
    bytes. On first use fc1.weight / weight_scale rows are reordered in place (swiglu_interleave_order); a later call
    the GEMM does not take runs the plain linear and undoes the order. None when fc1 was never reordered and this call
    is not eligible."""
    from sglang.kernels.ops.gemm import gb10_cute_fp8 as g
    from sglang.kernels.ops.quantization.token_fp8_fused import quantize_rows_by_partials_fp8, silu_mul_fp8

    values, scales = x
    weight, weight_scale = fc1.weight, fc1.weight_scale
    reordered = _fc1_rows_reordered(fc1)
    if not g.eligible(values, weight, scales, weight_scale, torch.bfloat16):
        if not reordered:
            return None
        hidden, _ = fc1(x)
        return silu_mul_fp8(_fc1_checkpoint_order(hidden))
    if not reordered:
        order = g.swiglu_interleave_order(weight.shape[1], weight.device)
        rows_view = weight.T  # [N, K], the contiguous storage
        rows_view.copy_(rows_view[order])
        flat_scale = weight_scale.view(-1)
        flat_scale.copy_(flat_scale[order])
        fc1._sgl_swiglu_keys = (_fc1_tensor_key(weight), _fc1_tensor_key(weight_scale))
    products, partials = g.fp8_cute_mm_swiglu(values, weight, scales, weight_scale)
    return quantize_rows_by_partials_fp8(products, partials)


def _tensor_version(x: torch.Tensor) -> int | None:
    """The tensor's in-place version counter; None for inference tensors (inference
    mode keeps none, and nothing between two blocks writes their input there)."""
    if x.is_inference():
        return None
    return x._version


class _ChainSlot:
    """Shared by a model's blocks: the handoff chain of the block-stack pass in progress."""

    __slots__ = ("chain",)

    def __init__(self) -> None:
        self.chain = None


class _BlockChain:
    """One pass of the block stack (token-FP8 blocks): a block hands
    the next block its attention input, normalized and quantized in the same kernel
    as its own MLP gated residual. The next block takes it only when it is called
    with that very tensor, unmodified, in the same pass. The model publishes the
    chain through a slot its blocks share, so it holds whatever runs the stack
    (the model's loop, or cache-dit's CachedBlocks, which calls the blocks with one
    set of kwargs and may skip them)."""

    __slots__ = ("blocks", "params", "pending")

    def __init__(self, blocks, params) -> None:
        self.blocks = blocks
        self.params = params
        self.pending = None

    def successor(self, index: int):
        """(next block, its AdaLN parameters) when they are known without computing them."""
        if index + 1 >= len(self.blocks):
            return None
        block = self.blocks[index + 1]
        if self.params is not None:
            return block, self.params[index + 1]
        if block.adaln_proj is None and block._adaln_cache_ref:
            cache = block._adaln_cache_ref[0]
            return block, cache.block_for_current_step(block.adaln_layer_index)
        return None

    def take(self, index: int, x: torch.Tensor, indices: torch.Tensor):
        pending, self.pending = self.pending, None
        if (
            pending is not None
            and pending[0] == index
            and pending[1] is x
            and pending[2] == _tensor_version(x)
            and pending[3] is indices
        ):
            return pending[4]
        return None


def _gate_rmsnorm_token_fp8(
    residual: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    norm: nn.Module,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    allow_inplace: bool,
    prequant_out: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]] | None:
    """_modulate_gate (BF16 table) followed by _modulate_rmsnorm_token_fp8(keep_bf16=False), in one kernel:
    (residual rows, (e4m3 rows, fp32 row scales)); None where either fast path would not run. prequant_out
    (e4m3 rows, fp32 row scales) receives the quantized rows instead of new tensors."""
    from sglang.kernels.ops.quantization.token_fp8_fused import (
        can_use_gate_rmsnorm_indexed_scale_shift_fp8,
        gate_rmsnorm_indexed_scale_shift_fp8,
    )

    if (
        residual.dtype != _BF16_DTYPE
        or norm.weight is None
        or not residual.is_cuda
        or not residual.is_contiguous()
        or not can_use_gate_rmsnorm_indexed_scale_shift_fp8(
            residual, gate, other, norm.weight, shift, scale, indices, indices
        )
    ):
        return None
    eps = norm.eps if norm.eps is not None else torch.finfo(residual.dtype).eps
    x, q, s = gate_rmsnorm_indexed_scale_shift_fp8(
        residual,
        gate,
        other,
        norm.weight,
        shift,
        scale,
        indices,
        eps,
        out=residual if allow_inplace else None,
        q_out=prequant_out[0] if prequant_out is not None else None,
        s_out=prequant_out[1] if prequant_out is not None else None,
    )
    return x, (q, s)


def _modulate_scale_shift(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Apply indexed affine modulation, reusing disposable CUDA BF16 input."""
    # Apply per-index affine modulation: x * (1 + scale[idx]) + shift[idx].
    if (
        x.is_cuda
        and x.dtype == _BF16_DTYPE
        and dtype == _BF16_DTYPE
        and shift.dtype == scale.dtype
        and x.is_contiguous()
        and shift.stride(-1) == scale.stride(-1) == 1
    ):
        # Serialized INT8 checkpoints keep the AdaLN tables in FP32.
        if shift.dtype == _BF16_DTYPE:
            return indexed_scale_shift_bf16_(x, shift, scale, indices)
        if shift.dtype == _FP32_DTYPE:
            return indexed_scale_shift_fp32_(x, shift, scale, indices)
    return (
        x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    ).to(dtype)


def _modulate_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
    allow_inplace: bool = True,
) -> torch.Tensor:
    """Apply an indexed gated residual, optionally reusing the input buffer."""
    # Apply the per-index gated residual: x + gate[idx] * other.
    if (
        x.is_cuda
        and x.dtype == _BF16_DTYPE
        and dtype == _BF16_DTYPE
        and other.dtype == _BF16_DTYPE
        and x.is_contiguous()
        and other.is_contiguous()
        and gate.stride(-1) == 1
    ):
        if gate.dtype == _BF16_DTYPE:
            if allow_inplace:
                return indexed_gate_bf16_(x, gate, other, indices)
            return indexed_gate_bf16(x, gate, other, indices)
        if gate.dtype == _FP32_DTYPE:
            if allow_inplace:
                return indexed_gate_fp32_(x, gate, other, indices)
            return indexed_gate_fp32(x, gate, other, indices)
    return (x + gate.index_select(0, indices) * other).to(dtype)


def _silu_mul(hidden: torch.Tensor, *, reuse_input: bool) -> torch.Tensor:
    if (
        hidden.is_cuda
        and hidden.dtype == _BF16_DTYPE
        and hidden.is_contiguous()
        and hidden.shape[-1] % 16 == 0
    ):
        if reuse_input:
            return silu_and_mul_with_activation_rounding_(hidden)
        # Quantized fc2 needs contiguous rows, so keep the fused result out of
        # the packed fc1 buffer while preserving the eager BF16 SiLU rounding.
        return silu_and_mul_with_activation_rounding(hidden)
    gate, up = hidden.chunk(2, dim=-1)
    return nn.functional.silu(gate) * up


def _apply_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: nn.RMSNorm,
    k_norm: nn.RMSNorm,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        q.is_cuda
        and q.dtype == _BF16_DTYPE
        and q.dtype == k.dtype == q_norm.weight.dtype == k_norm.weight.dtype
        and q.stride(-1) == k.stride(-1) == 1
        and q.stride(-2) == k.stride(-2) == head_dim
        and q_norm.eps == k_norm.eps
        and not torch.compiler.is_compiling()
        and current_platform.is_cuda()
    ):
        fused_inplace_qknorm(
            q,
            k,
            q_norm.weight,
            k_norm.weight,
            eps=q_norm.eps,
            head_dim=head_dim,
        )
        return q, k
    return q_norm(q), k_norm(k)


class MiniMaxH3Rope(nn.Module):
    """3D rope over (t, h, w); rotates 96 of 128 head dims (rotary_percent 0.75).

    Frequency layout concatenates temporal, height, and width embeddings twice,
    with 16 frequencies per axis (inv_freq = base^-(arange(0,32,2)/32)).
    """

    def __init__(self, inv_freq_len: int) -> None:
        super().__init__()
        self.register_buffer(
            "inv_freq",
            torch.empty(inv_freq_len, dtype=_FP32_DTYPE),
            persistent=True,
        )

    def forward(self, img_position_ids: torch.Tensor) -> torch.Tensor:
        """img_position_ids: [1, S, 3] (t, h, w) -> freqs [S, rot_dim=96]."""
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(
                "img_position_ids must be [1, S, 3], got "
                f"{list(img_position_ids.shape)}"
            )
        pos = img_position_ids[0].to(_FP32_DTYPE)  # [S, 3]
        per_axis = pos.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)  # [S, 3, 16]
        t_f, h_f, w_f = per_axis.unbind(dim=1)  # each [S, 16]
        half = torch.cat((t_f, h_f, w_f), dim=-1)  # [S, 48]
        return torch.cat((half, half), dim=-1)  # [S, 96]


def _rope_cos_sin_cache(freqs: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    """Build the activation-dtype cos|sin cache for fused Q/K RoPE."""
    half = freqs.shape[-1] // 2
    return (
        torch.cat(
            (torch.cos(freqs[:, :half]), torch.sin(freqs[:, :half])),
            dim=-1,
        )
        .to(dtype=dtype, copy=False)
        .contiguous()
    )


def _apply_rope_cos_sin(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate the first cached RoPE dims; pass the remaining head dims through."""
    rot_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat((x_rot, x_pass), dim=-1)


def _apply_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not q.is_cuda:
        half = cos_sin_cache.shape[-1] // 2
        cos_half, sin_half = cos_sin_cache.split(half, dim=-1)
        cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
        sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)
        return (
            _apply_rope_cos_sin(q, cos, sin),
            _apply_rope_cos_sin(k, cos, sin),
        )

    from sgl_kernel import rotary_embedding as apply_sgl_kernel_rotary_embedding

    apply_sgl_kernel_rotary_embedding(
        positions,
        q.view(q.shape[0], -1),
        k.view(k.shape[0], -1),
        q.shape[-1],
        cos_sin_cache,
        True,
    )
    return q, k


def _apply_rope(
    x: torch.Tensor,
    cos_sin_cache: torch.Tensor,
) -> torch.Tensor:
    """Apply the eager (non-CUDA) H3 RoPE path to one Q or K tensor."""
    half = cos_sin_cache.shape[-1] // 2
    cos_half, sin_half = cos_sin_cache.split(half, dim=-1)
    cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
    sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)
    return _apply_rope_cos_sin(x, cos, sin)


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.frequency_embedding_size = arch.timestep_input_dim
        self.proj_in = ColumnParallelLinear(
            arch.timestep_input_dim,
            arch.time_embed_hidden_size,
            bias=True,
            gather_output=False,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.proj_in",
        )
        self.proj_out = RowParallelLinear(
            arch.time_embed_hidden_size,
            arch.time_embed_dim,
            bias=True,
            input_is_parallel=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.proj_out",
        )
        self.register_buffer("_frequency_cache", None, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [M] -> [M, time_embed_dim] fp32.

        The sinusoidal embedding stays fp32 throughout and concatenates cosine
        values before sine values.
        """
        half = self.frequency_embedding_size // 2
        freqs = self._frequency_cache
        if freqs is None or freqs.device != t.device:
            # Construct this on the execution device once so the values keep
            # the established CUDA numerics without repeating arange/exp on
            # every denoise step.
            freqs = torch.exp(
                -math.log(10000.0)
                * torch.arange(half, dtype=_FP32_DTYPE, device=t.device)
                / half
            )
            self._frequency_cache = freqs
        args = t.to(_FP32_DTYPE)[:, None] * freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        hidden, _ = self.proj_in(t_freq)
        hidden = nn.functional.silu(hidden)
        out, _ = self.proj_out(hidden)
        return out


def _minimax_h3_bind_attention_backend(
    attention: MiniMaxH3Attention, dtype: torch.dtype
) -> None:
    if attention._attention_impl is None:
        attention._set_attention_backend(
            get_attn_backend(
                attention.head_dim,
                dtype,
                selected_attention_backend=attention._selected_attention_backend,
                attention_requirements=AttentionRequirements(packed_varlen=True),
            )
        )


# FlashAttention on Hopper and cuDNN SDPA on Blackwell give a head group the
# same bytes as those heads inside the full call (checked at H3's shapes)
_PIPELINED_ATTENTION_BACKENDS = (
    AttentionBackendEnum.FA,
    AttentionBackendEnum.DYNAMIC_CUDNN_SDPA,
)


def _minimax_h3_pipelined_dense_attention(
    attention: MiniMaxH3Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
    fill=None,
) -> torch.Tensor | None:
    """Dense attention with the Ulysses exchange pipelined over head groups.

    Returns None (caller keeps the sequential exchange) unless head-group
    pipelining is enabled and a dense backend that runs a head group exactly
    as it runs those heads in the full call would serve it.
    """
    groups = envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS
    if groups in (0, 1) or torch.compiler.is_compiling():
        return None
    if attention._attention_backend_enum not in _PIPELINED_ATTENTION_BACKENDS:
        return None
    impl = attention._attention_impl
    skip_softmax = getattr(impl, "_request_skip_softmax_threshold", None)
    if skip_softmax is not None and skip_softmax()[0]:
        return None
    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
        ulysses_pipelined_attention,
    )

    def attend(q_group, k_group, v_group):
        return impl.forward_varlen(
            q_group,
            k_group,
            v_group,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )

    return ulysses_pipelined_attention(q, k, v, attend, groups, fill=fill)


def _minimax_h3_qknorm_rope_pipelined_attention(
    attention: MiniMaxH3Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope_cache: tuple[torch.Tensor, torch.Tensor],
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
) -> torch.Tensor | None:
    """The pipelined attention with QK-norm + RoPE writing into the exchange.

    q/k are the raw projections. Each destination block gets its heads'
    normalized q and k written in place, so the in-place norm and the pack
    become one pass, and v moves on the copy engine. Same kernel arithmetic,
    so the result is bit-identical. Returns None, having written nothing,
    when the call cannot pipeline.
    """
    # under graph capture the forward keeps the in-place norm, and the pipeline
    # runs from the attention core's eager break point instead
    if (
        envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS in (0, 1)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    _minimax_h3_bind_attention_backend(attention, q.dtype)
    cos_sin_cache, positions = rope_cache
    head_dim = attention.head_dim
    q_weight, k_weight = attention.q_norm.weight, attention.k_norm.weight

    def fill(
        head_start: int, head_count: int, q_dst: torch.Tensor, k_dst: torch.Tensor
    ) -> None:
        heads = slice(head_start, head_start + head_count)
        fused_qknorm_rope_out_of_place(
            q[:, heads],
            k[:, heads],
            q_dst,
            k_dst,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            is_neox=True,
            eps=attention.q_norm.eps,
            head_dim=head_dim,
            rope_dim=cos_sin_cache.shape[-1],
            round_norm_before_rope=True,
        )

    return _minimax_h3_pipelined_dense_attention(
        attention,
        q,
        k,
        v,
        cu_seqlens=cu_seqlens,
        cu_seqlens_host=cu_seqlens_host,
        max_seqlen=max_seqlen,
        fill=fill,
    )


def _minimax_h3_local_e4m3h(
    attention,
    q,
    k,
    v,
    cu_seqlens_host: tuple[int, ...],
    query_block_mask: torch.Tensor | None,
    kv_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> "HeadScaledOperand | None":
    """One GPU under the GB10 delivery: the first packed document (H3's joint sequence) through the Sage path with the
    attention writing E4M3 rows of all heads into the out_proj operand; the short documents after it (H3's padding
    tail) attended densely and encoded with the same per-head scale. None (BF16 path) when the call does not fit or the
    attention kernel has no out_e4m3."""
    import inspect

    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
        load_bsa_attn_sm120_blk64_sage_fwd,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn_sm120_sage import (
        SubBlockSparseSageAttentionSM120Impl,
    )

    impl = attention._attention_impl
    if not isinstance(impl, SubBlockSparseSageAttentionSM120Impl) or not impl._sparse_ready(q, k):
        return None
    if "out_e4m3" not in inspect.signature(load_bsa_attn_sm120_blk64_sage_fwd()).parameters:
        return None  # FlashInfer's CAKE kernel: BF16 output only
    segments = [(a, b) for a, b in zip(cu_seqlens_host[:-1], cu_seqlens_host[1:]) if b > a]
    shortest = impl.schedule.min_seq_len
    if (
        not segments
        or segments[0][0] != 0
        or segments[0][1] - segments[0][0] < shortest
        or any(b - a >= shortest for a, b in segments[1:])
    ):
        return None
    total, heads, dim = q.shape
    used = segments[0][1]
    data = torch.empty((total, heads * dim), dtype=torch.float8_e4m3fn, device=q.device)
    table = torch.tensor([[data.data_ptr()], [heads * dim], [0]], dtype=torch.int64)
    v_scale = impl.sparse_attention_e4m3(
        q[:used].unsqueeze(0), k[:used].unsqueeze(0), v[:used].unsqueeze(0),
        sparse_query_block_mask=query_block_mask, out_e4m3=(table, used), kv_stats=kv_stats,
    )
    # The epilogue quantized head h with 448 / (2.25 max_d v_scale[h]); its consumer scale, same IEEE operations as
    # ulysses_head_pipeline's block scales: (2.25 max_d v_scale[h]) / 448 for every 512-row block.
    peak = v_scale[0].amax(dim=-1)
    scale = (peak * torch.full_like(peak, 2.25)) / torch.full_like(peak, 448.0)
    head_scale = scale[:, None].expand(heads, -(-total // 512)).contiguous()
    for a, b in segments[1:]:
        tail = impl._dense_segment(q[a:b].unsqueeze(0), k[a:b].unsqueeze(0), v[a:b].unsqueeze(0))[0]
        data[a:b] = (tail.float() / scale[None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(b - a, -1)
    if segments[-1][1] < total:
        data[segments[-1][1] :].view(torch.uint8).zero_()
    return HeadScaledOperand(data, head_scale)


class HeadScaledOperand(NamedTuple):
    """out_proj input as E4M3 [tokens, heads * 128] with head_scale [heads, ceil(tokens / 512)] FP32."""

    data: torch.Tensor
    head_scale: torch.Tensor


def _ulysses_padding_start(rows: int, cu_seqlens_host: tuple[int, ...] | None) -> int | None:
    """This Ulysses rank's first row of H3's padding document, or None when its shard of ``rows`` rows has none.

    The Ulysses Sage A2A path (FlashInfer's statistics and the Spark RDMA pipeline alike) takes the live prefix
    cu_seqlens_host[1] as used_sequence and requires every row after it to be zero: K sums, V abs-max and the Q group
    abs-max are reduced over whole shards. H3's AdaLN shift makes the padding rows nonzero, so they are zeroed first."""
    if cu_seqlens_host is None or len(cu_seqlens_host) != 3 or cu_seqlens_host[0] != 0:
        return None
    world, rank = get_ulysses_ctx()
    used, total = cu_seqlens_host[1], cu_seqlens_host[2]
    if total != rows * world or not 0 < used <= total or used >= (rank + 1) * rows:
        return None
    return max(used - rank * rows, 0)


def _minimax_h3_attention_core_impl(
    attention: MiniMaxH3Attention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
    ulysses_active: bool,
    subblock_sparse_query_block_mask: torch.Tensor | None = None,
    ring_active: bool = False,
    gate_compress: torch.Tensor | None = None,
    kv_stats: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    """Dynamic varlen attention and Ulysses/Ring collectives.

    ``kv_stats``: the Sage statistics the QKV epilogue already computed (MiniMaxH3Attention._qkv_norm_rope_projection),
    for the Spark RDMA path; q/k are then already normalized and rotated.

    This is the narrow BCG break point: projections, normalization, RoPE,
    residuals, and MLPs remain captured while the dynamic packed attention
    kernel and sequence-parallel collectives execute eagerly.
    """

    _minimax_h3_bind_attention_backend(attention, q.dtype)

    if (
        kv_stats is None
        and ulysses_active
        and not ring_active
        and attention._attention_backend_enum is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A
    ):
        # With kv_stats the QKV epilogue already projected the padding rows to zero (MiniMaxH3Attention.forward).
        pad_from = _ulysses_padding_start(q.shape[0], cu_seqlens_host)
        if pad_from is not None:
            q[pad_from:].zero_()
            k[pad_from:].zero_()
            v[pad_from:].zero_()

    if (
        _SPARK_RDMA_ATTENTION
        and q.dtype == torch.bfloat16
        and ulysses_active
        and not ring_active
        and attention._attention_backend_enum
        is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A
    ):
        from sglang.multimodal_gen.runtime.layers.attention.backends.sage_ulysses_route import (
            check_v2g_route,
        )

        admission = check_v2g_route(
            q, k, v, cu_seqlens_host=cu_seqlens_host, max_seqlen=max_seqlen,
            ulysses_active=ulysses_active, ring_active=ring_active,
        )
        if admission.enabled:
            from ulysses_head_pipeline.hq_sage.runtime import forward as rdma_forward
            from ulysses_head_pipeline.hq_sage.payload import live_prefix

            out = rdma_forward(
                q, k, v, used=live_prefix(cu_seqlens_host, max_seqlen),
                softmax_scale=attention.softmax_scale,
                mask=subblock_sparse_query_block_mask,
                layer_enabled=attention._attention_impl.layer_enabled,
                kv_stats=kv_stats,
                output="e4m3h" if attention._out_proj_takes_head_scaled() else "bf16",
            )
            if isinstance(out, tuple):
                # The out_proj operand itself (E4M3 data and one FP32 scale per 512 tokens x head), encoded where each
                # head was attended; MiniMaxH3Attention.forward runs the head-scaled GEMM. Valid until the next
                # attention layer's exchange.
                return HeadScaledOperand(*out)
            return out
    if (
        _GB10_DELIVERY
        and not ulysses_active
        and not ring_active
        and gate_compress is None
        and q.dtype == torch.bfloat16
        and cu_seqlens_host is not None
        and attention._attention_backend_enum is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A
        and attention._out_proj_takes_head_scaled()
    ):
        # The QKV epilogue's K sums / V abs-max over the joint sequence's live rows (see _qkv_norm_rope_projection).
        operand = _minimax_h3_local_e4m3h(
            attention, q, k, v, cu_seqlens_host, subblock_sparse_query_block_mask,
            kv_stats=kv_stats[:2] if kv_stats is not None else None,
        )
        if operand is not None:
            return operand

    if ulysses_active and not ring_active and gate_compress is None:
        out = _minimax_h3_pipelined_dense_attention(
            attention,
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
        )
        if out is not None:
            return out

    transport = None
    if ulysses_active:
        from sglang.multimodal_gen.runtime.layers.usp import (
            _usp_all_gather,
            _usp_input_all_to_all_packed_qkv,
            _usp_output_all_to_all,
        )
        from sglang.multimodal_gen.runtime.server_args import get_global_server_args

        args = get_global_server_args()
        sage_backends = (
            AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE,
            AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A,
        )
        if (
            not ring_active
            and attention.prefix.startswith("blocks.")
            and attention._attention_backend_enum in sage_backends
            and args.minimax_h3_ulysses_transport == "flashinfer-pcie"
        ):
            import torch.distributed as dist
            from sglang.multimodal_gen.runtime.distributed.device_communicators.flashinfer_ulysses_a2a import (
                get_flashinfer_ulysses_a2a,
            )
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_sp_group,
            )

            group = get_sp_group().ulysses_group
            world = dist.get_world_size(group)
            local_capacity = (args.minimax_h3_ulysses_max_seq_len + world - 1) // world
            if q.shape[0] > local_capacity:
                if args.minimax_h3_ulysses_strict:
                    raise ValueError("H3 Ulysses sequence exceeds declared capacity")
            else:
                transport = get_flashinfer_ulysses_a2a(
                    group,
                    q.device,
                    q.dtype,
                    capacity=3 * local_capacity * q.shape[1] * q.shape[2],
                    strict=args.minimax_h3_ulysses_strict,
                    max_shapes=args.minimax_h3_ulysses_max_sequence_geometries,
                )
                if transport is not None:
                    transport.prepare_geometry(
                        *q.shape,
                        q.dtype,
                        sage_qkv=attention._attention_backend_enum
                        is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A,
                    )

        if (
            attention._attention_backend_enum
            is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A
        ):
            from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn_sm120_sage_a2a import (
                subblock_sparse_sage_a2a_forward,
            )

            out = subblock_sparse_sage_a2a_forward(
                q,
                k,
                v,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
                softmax_scale=attention.softmax_scale,
                ulysses_active=ulysses_active,
                ring_active=ring_active,
                transport=transport,
                query_block_mask=subblock_sparse_query_block_mask,
                layer_enabled=attention._attention_impl.layer_enabled,
            )
            if out is not None:
                gathered = (
                    transport.exchange_output(out) if transport is not None else None
                )
                return (
                    gathered
                    if gathered is not None
                    else _usp_output_all_to_all(out[None], head_dim=2)[0]
                )
            if args.minimax_h3_ulysses_strict and attention.prefix.startswith(
                "blocks."
            ):
                raise RuntimeError(
                    "H3 strict mode: quantization-before-A2A route declined"
                )

        exchanged = (
            transport.exchange_input(torch.stack((q, k, v), dim=2))
            if transport is not None
            else None
        )
        q, k, v = (
            exchanged
            if exchanged is not None
            else _usp_input_all_to_all_packed_qkv(q, k, v)
        )

    if attention._attention_backend_enum is AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3:
        attn_metadata = (
            get_forward_context().attn_metadata
            if attention.prefix.startswith("blocks.")
            else None
        )
        # the gate stays on this rank's row shard; fold it after the output all-to-all
        fold_after_exchange = ulysses_active and gate_compress is not None
        attn_result = attention._attention_impl.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
            attn_metadata=attn_metadata,
            gate_compress=None if fold_after_exchange else gate_compress,
            return_compress=fold_after_exchange,
        )
        if fold_after_exchange:
            out, out_compress = attn_result
        else:
            out = attn_result
        if ulysses_active:
            out = _usp_output_all_to_all(out[None], head_dim=2)[0]
        if fold_after_exchange:
            _, ulysses_rank = get_ulysses_ctx()
            vsa_h3_fold_gate(
                out,
                gate_compress,
                _usp_all_gather(out_compress),
                attn_metadata,
                row_start=ulysses_rank * out.shape[0],
            )
        return out

    if ring_active:
        ring_ws, _ = get_ring_ctx()
        if attention._attention_backend_enum is not AttentionBackendEnum.FA:
            raise NotImplementedError(
                "MiniMax H3 ring parallelism requires the FlashAttention "
                "backend (matches --ring-degree's general restriction)."
            )
        # max_seqlen is cu_seqlens[1] (`used`) by construction -- the real,
        # non-padding row count ring needs, already a host int here.
        out = _ring_attention_varlen(
            q,
            k,
            v,
            attn_impl=attention._attention_impl,
            real_seq_len=max_seqlen,
            ring_ws=ring_ws,
        )
    else:
        if attention._attention_backend_enum in (
            AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN,
            AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE,
            AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A,
        ):
            impl = attention._attention_impl
            sparse_will_run = (
                cu_seqlens_host is not None
                and impl._sparse_ready(q, k)
                and any(
                    stop - start >= impl.schedule.min_seq_len
                    for start, stop in itertools.pairwise(cu_seqlens_host)
                )
            )
            if sparse_will_run and subblock_sparse_query_block_mask is None:
                raise ValueError(
                    "MiniMax H3 requires subblock_sparse_query_block_mask "
                    "when SubBlock sparse attention is active"
                )
            out = attention._attention_impl.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
                first_segment_sparse_query_block_mask=(
                    subblock_sparse_query_block_mask
                ),
            )
        else:
            out = attention._attention_impl.forward_varlen(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
            )
    if ulysses_active:
        gathered = transport.exchange_output(out) if transport is not None else None
        out = (
            gathered
            if gathered is not None
            else _usp_output_all_to_all(out[None], head_dim=2)[0]
        )
    return out


_minimax_h3_attention_core_bcg = eager_on_graph(True)(_minimax_h3_attention_core_impl)


class MiniMaxH3Attention(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        bcg_breakpoint: bool = True,
        cube_sparse_capable: bool = True,
    ) -> None:
        super().__init__()
        self.bcg_breakpoint = bcg_breakpoint
        self.tp_size = get_tp_world_size()
        if arch.num_attention_heads % self.tp_size:
            raise ValueError(
                "MiniMax H3 attention heads must be divisible by TP size: "
                f"{arch.num_attention_heads} % {self.tp_size} != 0"
            )
        self.total_num_heads = arch.num_attention_heads
        self.num_heads = self.total_num_heads // self.tp_size
        self.head_dim = arch.attention_head_dim
        self.inner_dim = self.total_num_heads * self.head_dim
        self.local_inner_dim = self.num_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.prefix = prefix
        self._attention_impl = None
        self._attention_backend_enum: AttentionBackendEnum | None = None
        # attention initializes on the first real QKV tensors, after the
        # component-loading context has ended; retain the transformer-scoped
        # selection so a component override is not silently lost at runtime
        self._selected_attention_backend = get_component_forced_attn_backend()
        # Cube metadata describes only the packed multimodal sequence. The
        # text-only token refiner must preserve the exact dense FA baseline.
        self._cube_sparse_capable = cube_sparse_capable
        # The checkpoint stores one fused qkv tensor. Each logical Q/K/V
        # matrix must be sharded independently; a plain ColumnParallelLinear
        # would instead slice across the concatenated tensor and is incorrect
        # for TP > 1.
        self.qkv_proj = MergedColumnParallelLinear(
            arch.hidden_size,
            [self.inner_dim] * 3,
            bias=False,
            gather_output=False,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        # explicit layout overrides checkpoint metadata and quantization inference
        if arch.checkpoint_qkv_layout is not None:
            checkpoint_qkv_is_native = arch.checkpoint_qkv_layout == "native"
        else:
            checkpoint_qkv_is_native = quant_config is not None and (
                quant_config.get_name() == "gguf"
                or quant_config.checkpoint_uses_native_qkv_layout
            )
            checkpoint_qkv_is_native = (
                checkpoint_qkv_is_native
                or arch.checkpoint_uses_diffusers_layout
                or not arch.qkv_checkpoint_grouped
            )
        if not checkpoint_qkv_is_native:
            self._install_qkv_weight_loader(arch)
        self.q_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.k_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self._qkv_norm_weights: torch.Tensor | None = None  # [2, head_dim] FP32 for the QKV epilogue
        self._qkv_norm_weights_key: tuple | None = None
        # cache width covers cos/sin for temporal, height, and width frequencies
        rope_dim = 6 * arch.rope_inv_freq_len
        # Not apply_qk_norm_rope: Q/K are [tokens, heads, head_dim] and the norms
        # are torch nn.RMSNorm, so the fused kernel is called directly.
        self._use_fused_qknorm_rope = (
            current_platform.is_cuda()
            and can_use_fused_inplace_qknorm_rope(
                arch.attention_head_dim,
                rope_dim,
                True,
                _BF16_DTYPE,
                cache_dtype=_BF16_DTYPE,
                round_norm_before_rope=True,
            )
        )
        self.out_proj = RowParallelLinear(
            self.inner_dim,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        # VSA compression gate; stays bf16 and unquantized (zero gate == pure sparse).
        self.to_gate_compress: ColumnParallelLinear | None = None
        if arch.has_gate_compress and prefix.startswith("blocks."):
            self.to_gate_compress = ColumnParallelLinear(
                arch.hidden_size,
                self.inner_dim,
                bias=False,
                gather_output=False,
                params_dtype=_BF16_DTYPE,
                quant_config=None,
                prefix=f"{prefix}.to_gate_compress",
            )
        # VDN-H3: None for the dense model and for the token refiner
        self.hybrid = MiniMaxH3VDNHybridAttention.build(
            arch, quant_config, prefix=prefix, local_heads=self.num_heads
        )

    def _set_attention_backend(self, backend) -> None:
        if (
            backend.get_enum() is AttentionBackendEnum.CUBE_SPARSE_ATTN
            and not self._cube_sparse_capable
        ):
            backend = get_attn_backend(
                self.head_dim,
                _BF16_DTYPE,
                selected_attention_backend=AttentionBackendEnum.FA,
            )
        impl_cls = backend.get_impl_cls()
        self._attention_impl = impl_cls(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            causal=False,
            softmax_scale=self.softmax_scale,
            num_kv_heads=self.num_heads,
            prefix=self.prefix,
            packed_trailing_padding=True,
        )
        # Ring only supports FA (see _minimax_h3_attention_core_impl); keep
        # the resolved enum alongside the impl instance instead of a second
        # get_attn_backend() call at the ring gate.
        self._attention_backend_enum = backend.get_enum()

    def _install_qkv_weight_loader(self, arch: MiniMaxH3DiTArchConfig) -> None:
        weight = self.qkv_proj.weight
        # h3 checkpoints interleave each attention head's Q, K, and V rows
        # this parameter needs reordering before the native QKV projection
        weight.checkpoint_mapping_unsafe = True
        base_loader = weight.weight_loader

        def _make_row_reorder(
            head_dim: int,
        ) -> Callable[[torch.Tensor], torch.Tensor]:
            def _reorder(loaded_weight: torch.Tensor) -> torch.Tensor:
                return _reorder_grouped_qkv_to_qkv(
                    loaded_weight,
                    num_query_groups=arch.num_attention_heads,
                    heads_per_group=1,
                    head_dim=head_dim,
                )

            return _reorder

        _reorder_checkpoint_weight = _make_row_reorder(arch.attention_head_dim)

        def _weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
            # The grouped checkpoint layout is
            # [num_query_groups, q_per_group + k + v] before splitting.
            # MiniMax H3 uses MHA, so checkpoint rows are per-head [q, k, v],
            # while SGLang stores [q_all, k_all, v_all].
            if _copy_grouped_qkv_tp_shard(
                param,
                loaded_weight,
                num_query_groups=arch.num_attention_heads,
                head_dim=arch.attention_head_dim,
                tp_rank=self.qkv_proj.tp_rank,
                tp_size=self.tp_size,
            ):
                return
            base_loader(param, _reorder_checkpoint_weight(loaded_weight))

        if hasattr(weight, "_weight_loader"):
            weight._weight_loader = _weight_loader
        else:
            weight.weight_loader = _weight_loader
        # rank-local FSDP must reorder grouped QKV before selecting each shard
        weight.rank_local_weight_transform = _reorder_checkpoint_weight

        # A quantized checkpoint stores metadata indexed by output row next to the
        # rows themselves (NVFP4 block scales, fp8 per-channel scales). Those rows
        # are permuted above, so the per-row metadata has to be permuted the same
        # way. Row count is the gate: a swizzled scale layout is not row-indexed,
        # and per-tensor scales are scalars, so both are passed through untouched.
        # A block-FP8 scale is row-indexed too, but in blocks rather than rows:
        # it carries one row per block of weight rows, so both its permutation
        # and the row count gating it are scaled down by the block height.
        qkv_rows = 3 * arch.num_attention_heads * arch.attention_head_dim
        block_rows = _qkv_scale_block_rows(self.qkv_proj, arch.attention_head_dim)
        for name, param in self.qkv_proj.named_parameters(recurse=False):
            if name == "weight":
                continue
            rows_per_scale_row = (
                block_rows if isinstance(param, BlockQuantScaleParameter) else 1
            )
            _install_qkv_row_reorder(
                param,
                _make_row_reorder(arch.attention_head_dim // rows_per_scale_row),
                qkv_rows // rows_per_scale_row,
            )

    def _forward_mps_streamed_attention(
        self,
        x: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
    ) -> torch.Tensor:
        """Run MPS attention without materializing the full QKV activation.

        H3's fused QKV output alone is roughly 1.45 GiB at 768px.  MPS shares
        unified memory with the host, so retaining it alongside the packed
        residual and SDPA workspace can evict the OS.  Build normalized K/V
        once, then project Q a small chunk at a time and immediately consume it
        through attention and the output projection.  The formula, weights,
        and complete K/V context are unchanged; this is intentionally limited
        to single-device MPS where Ulysses collectives are not active.
        """
        total = x.shape[0]
        key = torch.empty(
            (total, self.num_heads, self.head_dim), dtype=x.dtype, device=x.device
        )
        value = torch.empty_like(key)
        cos_sin_cache = None if rope_cache is None else rope_cache[0]

        # Do not retain Q while producing the K/V cache.  Dropping the chunk
        # before the next transfer keeps only two full-width attention tensors.
        for start in range(0, total, _MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE):
            stop = min(start + _MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE, total)
            qkv, _ = self.qkv_proj(x[start:stop])
            q_chunk, k_chunk, v_chunk = qkv.split(self.local_inner_dim, dim=-1)
            del q_chunk
            k_chunk = self.k_norm(k_chunk.view(-1, self.num_heads, self.head_dim))
            if cos_sin_cache is not None:
                k_chunk = _apply_rope(k_chunk, cos_sin_cache[start:stop])
            key[start:stop].copy_(k_chunk)
            value[start:stop].copy_(v_chunk.view(-1, self.num_heads, self.head_dim))
            del qkv, k_chunk, v_chunk
            torch.mps.synchronize()
            torch.mps.empty_cache()

        if self._attention_impl is None:
            self._set_attention_backend(
                get_attn_backend(
                    self.head_dim,
                    x.dtype,
                    attention_requirements=AttentionRequirements(packed_varlen=True),
                )
            )
        bounds = (
            cu_seqlens_host
            if cu_seqlens_host is not None
            else tuple(int(item) for item in cu_seqlens.tolist())
        )
        out = torch.empty_like(x)
        for sequence_start, sequence_stop in itertools.pairwise(bounds):
            if sequence_start == sequence_stop:
                continue
            keys = key[sequence_start:sequence_stop].unsqueeze(0)
            values = value[sequence_start:sequence_stop].unsqueeze(0)
            for start in range(
                sequence_start,
                sequence_stop,
                _MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE,
            ):
                stop = min(start + _MPS_QKV_PROJECTION_TOKEN_CHUNK_SIZE, sequence_stop)
                qkv, _ = self.qkv_proj(x[start:stop])
                q_chunk, k_chunk, v_chunk = qkv.split(self.local_inner_dim, dim=-1)
                del k_chunk, v_chunk
                for query_start in range(
                    start, stop, _MPS_ATTENTION_QUERY_TOKEN_CHUNK_SIZE
                ):
                    query_stop = min(
                        query_start + _MPS_ATTENTION_QUERY_TOKEN_CHUNK_SIZE, stop
                    )
                    q = self.q_norm(
                        q_chunk[query_start - start : query_stop - start].view(
                            -1, self.num_heads, self.head_dim
                        )
                    )
                    if cos_sin_cache is not None:
                        q = _apply_rope(q, cos_sin_cache[query_start:query_stop])
                    attention_out = self._attention_impl.forward(
                        q.unsqueeze(0), keys, values, None
                    )[0]
                    projected, _ = self.out_proj(
                        attention_out.reshape(
                            query_stop - query_start, self.local_inner_dim
                        )
                    )
                    out[query_start:query_stop].copy_(projected)
                    del q, attention_out, projected
                del qkv, q_chunk
                torch.mps.synchronize()
                torch.mps.empty_cache()

        del key, value
        torch.mps.empty_cache()
        return out

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int,
        subblock_sparse_query_block_mask: torch.Tensor | None = None,
        ulysses_active: bool = False,
        ring_active: bool = False,
        x_prequant: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """x: [T, hidden] packed thd rows -> [T, hidden].

        ``x_prequant``: ``x`` already quantized for ``qkv_proj`` as ``(fp8, scales)``.

        Operation order: fused qkv projection -> per-head q/k RMSNorm -> RoPE
        on q/k -> variable-length non-causal flash attention -> output projection.

        With Ulysses sequence parallelism, x holds this rank's row shard;
        qkv/norm/RoPE run locally, an all-to-all trades sequence for heads.
        Each rank attends the full sequence with heads/world_size local heads,
        so cu_seqlens retains global packed-document semantics. The inverse
        all-to-all restores the row shard before the output projection.
        """
        if x.device.type == "mps" and not ulysses_active:
            return self._forward_mps_streamed_attention(
                x,
                rope_cache=rope_cache,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
            )

        total = x.shape[0]
        kv_stats = None
        if self._qkv_epilogue_eligible(
            x_prequant, rope_cache, ulysses_active=ulysses_active, ring_active=ring_active
        ):
            # One GPU: H3 packs the joint sequence first, then padding; its K / V statistics cover the live rows only.
            live_rows = (
                cu_seqlens_host[1]
                if not ulysses_active and cu_seqlens_host is not None and len(cu_seqlens_host) == 3
                else None
            )
            pad_from = _ulysses_padding_start(total, cu_seqlens_host) if ulysses_active else None
            if pad_from is not None:
                # Ulysses: row scale 0 projects this shard's padding rows to zero (RMSNorm and RoPE keep them zero), so
                # the epilogue's Sage statistics cover the live rows only (see _ulysses_padding_start). The producer's
                # scales are left as they are.
                values, scales = x_prequant
                scales = scales.clone()
                scales[pad_from:] = 0
                x_prequant = (values, scales)
            qkv, kv_stats = self._qkv_norm_rope_projection(
                x_prequant, rope_cache, k_extremes=ulysses_active, live_rows=live_rows
            )
        else:
            qkv, _ = self.qkv_proj(x if x_prequant is None else x_prequant)
        q, k, v = qkv.split(self.local_inner_dim, dim=-1)
        q = q.view(total, self.num_heads, self.head_dim)
        k = k.view(total, self.num_heads, self.head_dim)
        v = v.view(total, self.num_heads, self.head_dim)
        if (
            self.hybrid is not None
            and self._attention_backend_enum
            is AttentionBackendEnum.HYBRID_WINDOW_ATTN_H3
        ):
            return self.hybrid(
                self,
                x,
                q,
                k,
                v,
                rope_cache=rope_cache,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
                ulysses_active=ulysses_active,
                ring_active=ring_active,
            )
        # The fused qk-norm/RoPE, pipelined Ulysses exchange and attention kernels
        # are untraceable, and the traceable fallback is slower than eager, so a
        # compiled DiT runs this section eager and compiles around it.
        attend = self._attend_eager if torch.compiler.is_compiling() else self._attend
        out = attend(
            x,
            q,
            k,
            v,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
            kv_stats=kv_stats,
        )
        if isinstance(out, HeadScaledOperand):
            return self._out_proj_head_scaled(out)
        out, _ = self.out_proj(out)
        return out

    def _qkv_epilogue_eligible(
        self,
        x_prequant: tuple[torch.Tensor, torch.Tensor] | None,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        ulysses_active: bool,
        ring_active: bool,
    ) -> bool:
        """The QKV projection runs as the norm/RoPE/statistics epilogue GEMM (fp8_cute_mm_qkv_norm_rope) under the GB10
        delivery, on the Spark RDMA head-group path or on one GPU, with the producer's token-FP8 rows and the
        delivery's per-channel FP8 qkv_proj."""
        if not (
            _GB10_DELIVERY
            and x_prequant is not None
            and rope_cache is not None
            and not ring_active
            # A graph would bake in this request's cos/sin tables (built outside the capture).
            and not torch.cuda.is_current_stream_capturing()
            and self._use_fused_qknorm_rope
            and self._attention_backend_enum is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A
            and self.qkv_proj.bias is None
            and self.qkv_proj.tp_size == 1
        ):
            return False
        from sglang.kernels.ops.gemm.gb10_cute_fp8 import eligible

        values, scales = x_prequant
        weight = self.qkv_proj.weight
        return eligible(values, weight, scales.reshape(-1), self.qkv_proj.weight_scale.reshape(-1), torch.bfloat16)

    def _qkv_norm_rope_projection(
        self,
        x_prequant: tuple[torch.Tensor, torch.Tensor],
        rope_cache: tuple[torch.Tensor, torch.Tensor],
        *,
        k_extremes: bool,
        live_rows: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """(qkv [rows, 3 * heads * head_dim] with normalized, rotated Q/K heads, kv_stats): the K column sums and V
        column abs-max as [1, heads, head_dim] FP32, Sage's Q 32-row group abs-max as [1, heads, slots] FP32 (None
        when the shard is not 32-row aligned), and with k_extremes (the Spark pipeline) on a shard of whole 64-row
        groups the column max of k and of -k per 16-row chunk [rows / 16, heads, 2, head_dim] FP32, from which the
        pipeline derives Sage's K group abs-max instead of FlashInfer's pass over K."""
        from sglang.kernels.ops.gemm.gb10_cute_fp8 import fp8_cute_mm_qkv_norm_rope

        key = (_fc1_tensor_key(self.q_norm.weight), _fc1_tensor_key(self.k_norm.weight))
        if self._qkv_norm_weights is None or self._qkv_norm_weights_key != key:
            # Rebuilt after a weight update (a new address or version of either norm weight).
            self._qkv_norm_weights = torch.stack(
                [self.q_norm.weight.detach().float(), self.k_norm.weight.detach().float()]
            ).contiguous()
            self._qkv_norm_weights_key = key
        values, scales = x_prequant
        cos, sin = _norm_rope_tables(rope_cache)
        rows = values.shape[0]
        k_minmax = k_extremes and rows % 64 == 0
        out = fp8_cute_mm_qkv_norm_rope(
            values,
            self.qkv_proj.weight,
            scales.reshape(-1),
            self.qkv_proj.weight_scale.reshape(-1).float(),
            norm_weights=self._qkv_norm_weights,
            cos=cos,
            sin=sin,
            heads=self.num_heads,
            eps=self.q_norm.eps,
            k_minmax=k_minmax,
        )
        qkv, partials, q_chunks = out[:3]
        heads = self.num_heads
        if live_rows is not None and live_rows < rows:
            # K sums / V abs-max of the live rows only (H3's padding rows are not zero): the partials of the 128-row
            # tiles below live_rows (a warp's 32 rows need not be contiguous), then the rest of the live rows directly.
            full = live_rows // 128
            k_sum = partials[: full * 4, :, 0].sum(dim=0)
            v_amax = partials[: full * 4, :, 1].amax(dim=0)
            if live_rows > full * 128:
                kv = qkv[full * 128 : live_rows, heads * self.head_dim :].view(-1, 2, heads, self.head_dim).float()
                k_sum = k_sum + kv[:, 0].sum(dim=0)
                v_amax = torch.maximum(v_amax, kv[:, 1].abs().amax(dim=0))
            k_sum, v_amax = k_sum[None], v_amax[None]
        else:
            k_sum = partials[:, :, 0].sum(dim=0, keepdim=False)[None]
            v_amax = partials[:, :, 1].amax(dim=0)[None]
        q_amax = None
        if rows % 32 == 0:
            # Every rank's shard starts on a 32-row group, so local group g is chunks 2g and 2g + 1; the trailing
            # slot of FlashInfer's [1, heads, (rows + 62) // 32] layout is a straddling group that cannot occur here.
            groups = rows // 32
            # 1e-7: FlashInfer's floor for every group it touches (all-zero padding groups included).
            grouped = q_chunks[: 2 * groups].view(groups, 2, self.num_heads, -1).amax(dim=(1, 3)).clamp_min(1e-7)
            q_amax = torch.zeros((1, self.num_heads, (rows + 62) // 32), dtype=torch.float32, device=qkv.device)
            q_amax[0, :, :groups] = grouped.t()
        if k_minmax:
            # The kernel sizes its chunk rows by 128-row tiles; chunks past the shard hold no rows.
            return qkv, (k_sum, v_amax, q_amax, out[3][: rows // 16])
        return qkv, (k_sum, v_amax, q_amax)

    def _out_proj_takes_head_scaled(self) -> bool:
        """out_proj can run the head-scaled CuTe GEMM on an E4M3 operand: a per-channel FP8 weight without bias or
        tensor parallelism (the GB10 delivery's); otherwise attention returns BF16 rows."""
        weight_scale = getattr(self.out_proj, "weight_scale", None)
        return (
            self.out_proj.weight.dtype == torch.float8_e4m3fn
            and weight_scale is not None
            and weight_scale.numel() == self.out_proj.weight.shape[1]
            and self.out_proj.bias is None
            and self.out_proj.tp_size == 1
        )

    def _out_proj_head_scaled(self, operand: HeadScaledOperand) -> torch.Tensor:
        """out_proj on the e4m3h operand: sglang's head-scaled CuTe GEMM with the layer's own per-channel E4M3
        weight ([K, N], stride (1, K)) and weight scale; no activation quantization runs here."""
        from sglang.kernels.ops.gemm.gb10_cute_fp8 import fp8_cute_mm_head_scaled

        weight = self.out_proj.weight
        weight_scale = getattr(self.out_proj, "weight_scale", None)
        if (
            weight.dtype != torch.float8_e4m3fn
            or weight_scale is None
            or weight_scale.numel() != weight.shape[1]
            or self.out_proj.bias is not None
            or self.out_proj.tp_size != 1
        ):
            raise ValueError("the e4m3h operand needs a per-channel FP8 out_proj without bias or tensor parallelism")
        return fp8_cute_mm_head_scaled(
            operand.data, weight, operand.head_scale, weight_scale.reshape(-1).float()
        )

    def _attend(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
        subblock_sparse_query_block_mask: torch.Tensor | None,
        ulysses_active: bool,
        ring_active: bool,
        kv_stats: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """q/k/v [T, heads, head_dim] -> attention output [T, heads * head_dim].

        ``kv_stats``: the QKV epilogue already normalized and rotated q/k and computed the Sage statistics."""
        total = x.shape[0]
        if kv_stats is not None:
            pass
        elif rope_cache is None:
            q, k = _apply_qk_norm(
                q,
                k,
                self.q_norm,
                self.k_norm,
                self.head_dim,
            )
        else:
            cos_sin_cache, positions = rope_cache
            if self._use_fused_qknorm_rope:
                if ulysses_active and not ring_active:
                    out = _minimax_h3_qknorm_rope_pipelined_attention(
                        self,
                        q,
                        k,
                        v,
                        rope_cache,
                        cu_seqlens=cu_seqlens,
                        cu_seqlens_host=cu_seqlens_host,
                        max_seqlen=max_seqlen,
                    )
                    if out is not None:
                        return out.reshape(total, self.num_heads * self.head_dim)
                fused_inplace_qknorm_rope(
                    q,
                    k,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos_sin_cache,
                    positions,
                    is_neox=True,
                    eps=self.q_norm.eps,
                    head_dim=self.head_dim,
                    rope_dim=cos_sin_cache.shape[-1],
                    round_norm_before_rope=True,
                )
            else:
                q, k = _apply_qk_norm(
                    q,
                    k,
                    self.q_norm,
                    self.k_norm,
                    self.head_dim,
                )
                q, k = _apply_rope_qk(q, k, cos_sin_cache, positions)

        gate_compress = None
        if (
            self._attention_backend_enum is AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
            and self.to_gate_compress is not None
        ):
            gate_flat, _ = self.to_gate_compress(x)
            gate_compress = gate_flat.view(total, self.num_heads, self.head_dim)

        attention_core = (
            _minimax_h3_attention_core_bcg
            if self.bcg_breakpoint
            else _minimax_h3_attention_core_impl
        )
        out = attention_core(
            self,
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
            gate_compress=gate_compress,
            kv_stats=kv_stats,
        )
        if isinstance(out, HeadScaledOperand):
            return out
        return out.reshape(total, self.num_heads * self.head_dim)

    _attend_eager = torch.compiler.disable(_attend)


class MiniMaxH3MLP(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        # As with qkv, gate and up are two independently sharded logical
        # matrices even though the checkpoint stores them fused.
        self.fc1 = MergedColumnParallelLinear(
            arch.hidden_size,
            [arch.ffn_hidden_size] * 2,
            bias=False,
            gather_output=False,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
        )
        # Chunk the fused fc1 output as [gate, up], then compute
        # silu(gate) * up.
        self.fc2 = RowParallelLinear(
            arch.ffn_hidden_size,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )
        self.reuse_fc1_activation = quant_config is None or (
            quant_config.get_name() == "gguf"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, tuple) and x.device.type == "mps":
            out = torch.empty_like(x)
            for start in range(0, x.shape[0], _MPS_MLP_TOKEN_CHUNK_SIZE):
                stop = min(start + _MPS_MLP_TOKEN_CHUNK_SIZE, x.shape[0])
                hidden, _ = self.fc1(x[start:stop])
                hidden = _silu_mul(hidden, reuse_input=self.reuse_fc1_activation)
                chunk, _ = self.fc2(hidden)
                out[start:stop].copy_(chunk)
                del hidden, chunk
                torch.mps.synchronize()
                torch.mps.empty_cache()
            return out
        if (
            isinstance(x, tuple)
            and not self.reuse_fc1_activation
            and _accepts_token_fp8_input(self.fc1)
            and _accepts_token_fp8_input(self.fc2)
        ):
            token = _fc1_swiglu_token_fp8(self.fc1, x)
            if token is not None:
                out, _ = self.fc2(token)
                return out
        hidden, _ = self.fc1(x)
        if _fc1_rows_reordered(self.fc1):
            hidden = _fc1_checkpoint_order(hidden)
        if _accepts_mxfp8_input(self.fc2) and can_use_silu_mul_mxfp8(hidden):
            out, _ = self.fc2(silu_mul_mxfp8(hidden))
            return out
        if (
            not self.reuse_fc1_activation
            and _accepts_token_fp8_input(self.fc2)
            and hidden.shape[-1] % 16 == 0
        ):
            from sglang.kernels.ops.quantization.token_fp8_fused import (
                can_use_silu_mul_fp8,
                silu_mul_fp8,
            )

            if can_use_silu_mul_fp8(hidden):
                # The rounded SwiGLU (_silu_mul's CUDA path) quantized per token in the same pass.
                out, _ = self.fc2(silu_mul_fp8(hidden))
                return out
        hidden = _silu_mul(hidden, reuse_input=self.reuse_fc1_activation)
        out, _ = self.fc2(hidden)
        return out


class MiniMaxH3AdalnProj(nn.Module):
    """SiLU + zero-init linear over unique condition embeddings.

    Per block, three modalities each produce six H-wide vectors:
    [M, t_dim] -> [M, 3*6H] -> view(M*3, 6H) -> chunk(6).
    The final layer uses one modality and produces two H-wide vectors:
    [M, t_dim] -> [M, 2H] -> chunk(2).
    """

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        out_features: int,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        expand_ratio: int,
        modality_num: int,
    ) -> None:
        super().__init__()
        if out_features != expand_ratio * arch.hidden_size * modality_num:
            raise ValueError(
                "adaln out_features mismatch: "
                f"{out_features} != {expand_ratio}*{arch.hidden_size}*{modality_num}"
            )
        self.expand_ratio = expand_ratio
        self.modality_num = modality_num
        self.hidden_size = arch.hidden_size
        # Curve checkpoints store both the sampled curve and their reduced
        # AdaLN projections in FP32. Preserve that precision island to match
        # the published pruned implementation; these outputs intentionally do
        # not enter the BF16-only fused modulation kernels.
        params_dtype = _FP32_DTYPE if arch.adaln_curve_grid is not None else _BF16_DTYPE
        self.linear = ColumnParallelLinear(
            arch.time_embed_dim,
            out_features,
            bias=True,
            gather_output=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.linear",
        )

    def project_local(self, adaln_input: torch.Tensor) -> torch.Tensor:
        x, _ = self.linear(adaln_input)
        return x

    def split_output(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        m = x.shape[0]
        x = x.view(m * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(x.chunk(self.expand_ratio, dim=-1))

    def forward(self, adaln_input: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Project the post-SiLU embedding in its checkpoint-defined dtype."""
        x = self.project_local(adaln_input)
        if get_tp_world_size() > 1:
            x = tensor_model_parallel_all_gather(x)
        return self.split_output(x)


class MiniMaxH3TokenRefinerBlock(nn.Module):
    """Standard pre-norm transformer block without AdaLN or RoPE."""

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        # The whole dynamic text-refiner/scatter phase is one BCG break point;
        # do not nest per-attention graph breaks inside it.
        self.attn = MiniMaxH3Attention(
            arch,
            quant_config,
            prefix=f"{prefix}.attn",
            bcg_breakpoint=False,
            cube_sparse_capable=False,
        )
        self.mlp = MiniMaxH3MLP(arch, quant_config, prefix=f"{prefix}.mlp")

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x),
            rope_cache=None,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
        )
        x = x + self.mlp(self.norm2(x))
        return x


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                MiniMaxH3TokenRefinerBlock(
                    arch,
                    quant_config,
                    prefix=f"{prefix}.blocks.{index}",
                )
                for index in range(arch.token_refiner_num_layers)
            ]
        )
        self.final_norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int,
    ) -> torch.Tensor:
        for block in self.blocks:
            x = block(
                x,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
            )
        return self.final_norm(x)


class MiniMaxH3DiTBlock(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        use_adaln_cache: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        MINIMAX_H3_NORM_MODULATE.mark(self)
        self.attn = MiniMaxH3Attention(
            arch,
            quant_config,
            prefix=f"{prefix}.attn",
        )
        self.mlp = MiniMaxH3MLP(arch, quant_config, prefix=f"{prefix}.mlp")
        self.adaln_proj = (
            None
            if use_adaln_cache
            else MiniMaxH3AdalnProj(
                arch,
                arch.adaln_out_features,
                quant_config,
                prefix=f"{prefix}.adaln_proj",
                expand_ratio=6,
                modality_num=MINIMAX_H3_ADALN_MODALITY_NUM,
            )
        )
        self.preserve_input_for_cache_dit = False
        # Set by Cache-DiT's Fn-block call on the steps whose residual-diff decision can be made early
        # (cache/h3_cache_early_decision.py): the FFN tail then runs in two row batches and reports them.
        self._cache_early_probe = None
        self.adaln_layer_index = -1
        # position in the model's block stack and the model's chain slot
        self._stack_index = -1
        self._chain_slot: tuple[_ChainSlot, ...] = ()
        # A tuple prevents nn.Module from registering the shared cache once
        # per layer and duplicating its state_dict paths.
        self._adaln_cache_ref: tuple[MiniMaxH3AdalnCache, ...] = ()

    def _norm1_rows_unread(self) -> bool:
        """The attention takes its input as token FP8 and reads only the shape of the
        BF16 rows (no VDN hybrid branch, no gate compression)."""
        return (
            not _accepts_mxfp8_input(self.attn.qkv_proj)
            and MINIMAX_H3_NORM_MODULATE.is_enabled(self)
            and _accepts_token_fp8_input(self.attn.qkv_proj)
            and self.attn.hybrid is None
            and self.attn.to_gate_compress is None
        )

    def _mlp_tail_two_batches(
        self, x, h_token, gate_mlp, combined_indices, chain, probe, first: int
    ) -> torch.Tensor:
        """The token-FP8 FFN tail (fc1 + SwiGLU, fc2, gated residual, and the handoff to the next block's norm1 when
        the chain has one) over rows [0, first) and then [first, T), reporting the finished rows to Cache-DiT's
        early-decision probe after each batch. Every step here is row-local and both GEMMs stay on the same CuTe
        kernel (first_batch_rows keeps both batches at or above its M floor); both batches write their rows of x and
        of one handed prequant buffer, so x and the prequant hold the bytes of the one-batch tail."""
        q, s = h_token
        rows = x.shape[0]
        successor = chain[0].successor(chain[1]) if chain is not None else None
        hand = successor is not None and successor[0]._norm1_rows_unread()
        prequant = (
            (
                torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device),
                torch.empty((rows, 1), dtype=torch.float32, device=x.device),
            )
            if hand
            else None
        )
        for start, stop in ((0, first), (first, rows)):
            h = self.mlp((q[start:stop], s[start:stop]))
            part = x[start:stop]
            indices = combined_indices[start:stop]
            handed = None
            if hand:
                block, params = successor
                handed = _gate_rmsnorm_token_fp8(
                    part,
                    gate_mlp,
                    h,
                    block.norm1,
                    params[0],
                    params[1],
                    indices,
                    allow_inplace=True,
                    prequant_out=(prequant[0][start:stop], prequant[1][start:stop]),
                )
            if handed is None:
                hand = False
                out = _modulate_gate(part, gate_mlp, h, indices, dtype=_BF16_DTYPE)
            else:
                out = handed[0]
            if out.data_ptr() != part.data_ptr():
                part.copy_(out)
            if start == 0:
                probe.first_rows_done(x[:first])
        probe.all_rows_done(x)
        if hand:
            chain[0].pending = (
                chain[1] + 1,
                x,
                _tensor_version(x),
                combined_indices,
                prequant,
            )
        return x

    def forward(
        self,
        x: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_cache: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None = None,
        max_seqlen: int,
        subblock_sparse_query_block_mask: torch.Tensor | None = None,
        ulysses_active: bool = False,
        ring_active: bool = False,
        adaln_params: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """x: [T, H]; adaln_input: [M, t_dim]; combined_indices: [T]
        (= inverse_indices * modality_num + token_tags.clamp(min=0)).

        Each block computes AdaLN parameters once, then applies
        norm1 -> scale/shift -> attention -> gated residual, followed by
        norm2 -> scale/shift -> MLP -> gated residual.
        """
        if adaln_params is None:
            if self.adaln_proj is not None:
                adaln_params = self.adaln_proj(adaln_input)
            elif self._adaln_cache_ref:
                adaln_params = self._adaln_cache_ref[0].block_for_current_step(
                    self.adaln_layer_index
                )
            else:
                raise ValueError("MiniMax H3 AdaLN cache parameters are required")
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaln_params
        chain = (
            (self._chain_slot[0].chain, self._stack_index)
            if self._chain_slot and self._chain_slot[0].chain is not None
            else None
        )
        # Cache-DiT retains the inputs to its Fn and Mn block ranges. Only the
        # first gated residual writes to that tensor; the second one operates on
        # a block-local buffer.
        residual = x
        h_prequant = None
        if _accepts_mxfp8_input(self.attn.qkv_proj):
            h = self.norm1(x)
            if can_use_mxfp8_swizzled(h):
                # the bf16 modulated rows stay in h for the VDN branch projections
                h, h_fp8, h_scales = indexed_scale_shift_mxfp8_(
                    h, shift_msa, scale_msa, combined_indices, keep_bf16=True
                )
                h_prequant = (h_fp8, h_scales)
            else:
                h = _modulate_scale_shift(
                    h, shift_msa, scale_msa, combined_indices, dtype=_BF16_DTYPE
                )
        else:
            fused_norm = MINIMAX_H3_NORM_MODULATE.is_enabled(self)
            # With x_prequant the attention reads the BF16 rows only in its VDN
            # hybrid branch and its gate compression; otherwise only their shape
            # and device, for which the block input stands in.
            rows_unread = (
                self.attn.hybrid is None
                and self.attn.to_gate_compress is None
            )
            handed = (
                chain[0].take(chain[1], x, combined_indices)
                if chain is not None
                else None
            )
            token = (
                (None, handed)
                if handed is not None and self._norm1_rows_unread()
                else _modulate_rmsnorm_token_fp8(
                    x,
                    self.norm1,
                    shift_msa,
                    scale_msa,
                    combined_indices,
                    keep_bf16=not rows_unread,
                )
                if fused_norm and _accepts_token_fp8_input(self.attn.qkv_proj)
                else None
            )
            if token is not None:
                # bf16 rows kept unless unread: the attention reads their shape/device and the hybrid branch reads them.
                h, h_prequant = token
                if h is None:
                    h = x
            else:
                h = _modulate_rmsnorm_scale_shift(
                    x,
                    self.norm1,
                    shift_msa,
                    scale_msa,
                    combined_indices,
                    dtype=_BF16_DTYPE,
                    fused=fused_norm,
                )
        h = self.attn(
            h,
            x_prequant=h_prequant,
            rope_cache=rope_cache,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
            ulysses_active=ulysses_active,
            ring_active=ring_active,
        )
        gated = (
            _gate_rmsnorm_token_fp8(
                residual,
                gate_msa,
                h,
                self.norm2,
                shift_mlp,
                scale_mlp,
                combined_indices,
                allow_inplace=not self.preserve_input_for_cache_dit,
            )
            if not _accepts_mxfp8_input(self.mlp.fc1)
            and MINIMAX_H3_NORM_MODULATE.is_enabled(self)
            and _accepts_token_fp8_input(self.mlp.fc1)
            else None
        )
        if gated is not None:
            x, h_token = gated
            probe = self._cache_early_probe
            # The probe reads the block input after the block: only with that input preserved (Cache-DiT's
            # set_cache_dit_input_preservation), which every rank has alike.
            if probe is not None and self.preserve_input_for_cache_dit and x.dim() == 2 and x.is_contiguous():
                from sglang.multimodal_gen.runtime.cache.h3_cache_early_decision import (
                    first_batch_rows,
                )

                first = first_batch_rows(x.shape[0])
                if first is not None:
                    return self._mlp_tail_two_batches(
                        x, h_token, gate_mlp, combined_indices, chain, probe, first
                    )
            h = self.mlp(h_token)
            successor = chain[0].successor(chain[1]) if chain is not None else None
            if successor is not None and successor[0]._norm1_rows_unread():
                block, params = successor
                handed = _gate_rmsnorm_token_fp8(
                    x,
                    gate_mlp,
                    h,
                    block.norm1,
                    params[0],
                    params[1],
                    combined_indices,
                    allow_inplace=True,
                )
                if handed is not None:
                    x, prequant = handed
                    chain[0].pending = (
                        chain[1] + 1,
                        x,
                        _tensor_version(x),
                        combined_indices,
                        prequant,
                    )
                    return x
            return _modulate_gate(
                x,
                gate_mlp,
                h,
                combined_indices,
                dtype=_BF16_DTYPE,
            )
        x = _modulate_gate(
            residual,
            gate_msa,
            h,
            combined_indices,
            dtype=_BF16_DTYPE,
            allow_inplace=not self.preserve_input_for_cache_dit,
        )

        residual = x
        if _accepts_mxfp8_input(self.mlp.fc1):
            h = self.norm2(x)
            if can_use_mxfp8_swizzled(h):
                _, h_fp8, h_scales = indexed_scale_shift_mxfp8_(
                    h, shift_mlp, scale_mlp, combined_indices, keep_bf16=False
                )
                h = self.mlp((h_fp8, h_scales))
            else:
                h = _modulate_scale_shift(
                    h, shift_mlp, scale_mlp, combined_indices, dtype=_BF16_DTYPE
                )
                h = self.mlp(h)
        else:
            fused_norm = MINIMAX_H3_NORM_MODULATE.is_enabled(self)
            token = (
                _modulate_rmsnorm_token_fp8(
                    x, self.norm2, shift_mlp, scale_mlp, combined_indices, keep_bf16=False
                )
                if fused_norm and _accepts_token_fp8_input(self.mlp.fc1)
                else None
            )
            if token is not None:
                h = self.mlp(token[1])
            else:
                h = _modulate_rmsnorm_scale_shift(
                    x,
                    self.norm2,
                    shift_mlp,
                    scale_mlp,
                    combined_indices,
                    dtype=_BF16_DTYPE,
                    fused=fused_norm,
                )
                h = self.mlp(h)
        # `residual` is block-local here (see above), so this stays in-place
        # even while Cache-DiT is attached.
        return _modulate_gate(
            residual,
            gate_mlp,
            h,
            combined_indices,
            dtype=_BF16_DTYPE,
        )


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        use_adaln_cache: bool = False,
    ) -> None:
        super().__init__()
        video_patch_dim = (
            arch.latents_dim
            * arch.patch_size[0]
            * arch.patch_size[1]
            * arch.patch_size[2]
        )
        self.norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)
        self.adaln_proj = (
            None
            if use_adaln_cache
            else MiniMaxH3AdalnProj(
                arch,
                arch.final_adaln_out_features,
                quant_config,
                prefix=f"{prefix}.adaln_proj",
                expand_ratio=2,
                modality_num=1,
            )
        )
        self.video_out = ColumnParallelLinear(
            arch.hidden_size,
            video_patch_dim,
            bias=True,
            gather_output=False,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.video_out",
        )
        self.audio_out = ColumnParallelLinear(
            arch.hidden_size,
            arch.audio_latents_dim,
            bias=True,
            gather_output=False,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix=f"{prefix}.audio_out",
        )
        # Parallel Decoding Distillation heads, one per denoise step, loaded by
        # `load_pdd_fused_heads`. None on every ordinary run.
        self._pdd_heads: dict[str, torch.Tensor] | None = None

    def load_pdd_fused_heads(self, path: str) -> None:
        """Swap the two output heads for a per-step stack (PDD).

        PDD replicates the final linear layer once per time interval and lets one
        backbone evaluation advance a whole block of them; the per-block heads
        fuse into one because H3's euler-eta0 step is linear in the predicted
        velocity. `tools/fuse_minimax_h3_pdd_heads.py` does that fusion offline,
        leaving one head per denoise step.
        """
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            heads = {k: f.get_tensor(k) for k in f.keys()}
        steps = heads["video_out.weight"].shape[0]
        for name in ("video_out", "audio_out"):
            projection = getattr(self, name)
            for suffix, shape in (
                ("weight", (steps, projection.output_size, projection.input_size)),
                ("bias", (steps, projection.output_size)),
            ):
                key = f"{name}.{suffix}"
                if steps == 0 or heads[key].shape != shape:
                    raise ValueError(f"MiniMax-H3 PDD {key} must have shape {shape}")
                width = projection.output_size_per_partition
                heads[key] = heads[key].narrow(1, projection.tp_rank * width, width)
        self._pdd_heads = heads
        logger.info("MiniMax-H3 PDD: %d fused output heads loaded from %s", steps, path)

    def _pdd_project(self, h: torch.Tensor, name: str) -> torch.Tensor:
        heads = self._pdd_heads
        step = int(get_forward_context().current_timestep)
        stack = heads[f"{name}.weight"]
        if not 0 <= step < stack.shape[0]:
            raise ValueError(
                f"MiniMax-H3 PDD has {stack.shape[0]} fused heads but the loop is at "
                f"step {step}; run with --num-inference-steps {stack.shape[0]} "
                "(num_inference_steps counts denoise transitions)."
            )
        weight = stack[step].to(device=h.device, dtype=h.dtype)
        bias = heads[f"{name}.bias"][step].to(device=h.device, dtype=h.dtype)
        return torch.nn.functional.linear(h, weight, bias)

    def logits_columns(self) -> int:
        """Columns of one row of the video and audio logits together (what the SP logits gather moves per row; fp32)."""
        if self._pdd_heads is not None:
            heads = self._pdd_heads
            return int(heads["video_out.weight"].shape[1]) + int(heads["audio_out.weight"].shape[1])
        return self.video_out.output_size_per_partition + self.audio_out.output_size_per_partition

    def _project(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._pdd_heads is not None:
            return self._pdd_project(h, "video_out"), self._pdd_project(h, "audio_out")
        video, _ = self.video_out(h)
        audio, _ = self.audio_out(h)
        return video, audio

    def forward(
        self,
        x: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
        adaln_params: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project all rows into TP-local video/audio output shards.

        Apply single-modality shift/scale AdaLN to the final normalized
        activations, cast to fp32, then apply both output heads to all rows.
        The model gathers output columns only after selecting live media rows,
        preserving the GEMM shape while reducing collective payload.
        """
        if adaln_params is None:
            if self.adaln_proj is None:
                raise ValueError("MiniMax H3 AdaLN cache parameters are required")
            adaln_params = self.adaln_proj(adaln_input)
        shift, scale = adaln_params
        if x.device.type == "mps":
            video = audio = None
            for start in range(0, x.shape[0], _MPS_MLP_TOKEN_CHUNK_SIZE):
                stop = min(start + _MPS_MLP_TOKEN_CHUNK_SIZE, x.shape[0])
                h = _modulate_rmsnorm_scale_shift(
                    x[start:stop],
                    self.norm,
                    shift,
                    scale,
                    inverse_indices[start:stop],
                    dtype=_BF16_DTYPE,
                ).to(_FP32_DTYPE)
                video_chunk, audio_chunk = self._project(h)
                if video is None:
                    video = torch.empty(
                        (x.shape[0], video_chunk.shape[-1]),
                        dtype=video_chunk.dtype,
                        device=x.device,
                    )
                    audio = torch.empty(
                        (x.shape[0], audio_chunk.shape[-1]),
                        dtype=audio_chunk.dtype,
                        device=x.device,
                    )
                video[start:stop].copy_(video_chunk)
                audio[start:stop].copy_(audio_chunk)
                del h, video_chunk, audio_chunk
                torch.mps.synchronize()
                torch.mps.empty_cache()
            assert video is not None and audio is not None
            return video, audio
        h = _modulate_rmsnorm_scale_shift(
            x, self.norm, shift, scale, inverse_indices, dtype=_BF16_DTYPE
        )
        # Preserve full precision through both final output projections.
        h = h.to(_FP32_DTYPE)
        return self._project(h)


def _reject_adaln_lora(names: list[str]) -> None:
    """Reject LoRA names touching adaln_proj; callers gate on cache mode.

    Cache modes prune the adaln_proj modules, so these deltas have nothing to
    attach to: they would be dropped without a trace while the rebuild keeps
    reading base weights from the checkpoint.
    """
    adaln_names = sorted(name for name in names if "adaln_proj" in name)
    if not adaln_names:
        return
    raise ValueError(
        "MiniMax H3 AdaLN cache modes (--minimax-h3-adaln-online / "
        "--minimax-h3-adaln-cache-path) cannot apply LoRA deltas on "
        f"adaln_proj ({len(adaln_names)} name(s), e.g. {adaln_names[0]!r}); "
        "serve this adapter with resident AdaLN weights"
    )


def _h3_checkpoint_is_quantized(quant_config: QuantizationConfig | None) -> bool:
    """AdaLN rebuild needs source checkpoint rows, before online conversion."""
    if quant_config is None:
        return False
    flags = {
        "fp8": "is_checkpoint_fp8_serialized",
        "mxfp8": "is_checkpoint_fp8_serialized",
        "mxfp4": "is_checkpoint_mxfp4_serialized",
        "mxfp4_npu": "is_checkpoint_mxfp4_npu_serialized",
    }
    flag = flags.get(quant_config.get_name())
    return True if flag is None else bool(getattr(quant_config, flag, True))


def _adaln_table_device(weights_device: torch.device) -> torch.device:
    """Where the AdaLN table lives: the compute device, not where the DiT weights sit at load.

    With CPU or layerwise offload the DiT is loaded on the CPU and moved to the
    accelerator per request; the table is not part of that move and is used
    on this rank's device (CUDA or MPS alike).
    """
    if weights_device.type != "cpu":
        return weights_device
    return get_local_torch_device()


class MiniMaxH3DiTModel(SpectrumMixin, BaseDiT, LayerwiseOffloadableModuleMixin):
    _aliases = (
        "MiniMaxH3Transformer3DModel",
        "MiniMaxH3PrunedTransformer3DModel",
    )
    _fsdp_shard_conditions = (is_block,)
    # refine_prompt_embeds drives a forward pass outside __call__.
    _fsdp_forward_methods = ("refine_prompt_embeds",)
    # parameters mix fp32 (patch projections, timestep embedder, and output
    # heads) with bf16 blocks; FSDP must gather in each parameter's own dtype
    _fsdp_mixed_dtype_params = True
    mps_stream_non_layer_weights = True
    _compile_conditions = (is_block,)
    param_names_mapping = _ARCH_DEFAULTS.param_names_mapping
    reverse_param_names_mapping = _ARCH_DEFAULTS.reverse_param_names_mapping
    lora_param_names_mapping = _ARCH_DEFAULTS.lora_param_names_mapping

    def prepare_lora_adapter(
        self, adapter: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Project released-checkpoint AdaLN LoRAs onto pruned coordinates."""
        _reject_non_lora_delta_tensors(adapter)
        if self._adaln_precomputed:
            _reject_adaln_lora(list(adapter))
        full_width = self.arch.adaln_affine_input_dim
        if full_width is None:
            return adapter

        suffix = ".adaln_proj.linear.lora_A"
        a_keys = sorted(key for key in adapter if key.endswith(suffix))
        if not a_keys:
            return adapter
        widths = {int(adapter[key].shape[-1]) for key in a_keys}
        if widths == {self.arch.time_embed_dim}:
            return adapter
        if widths != {full_width}:
            raise ValueError(
                "MiniMax H3 pruned AdaLN LoRA inputs must be uniformly "
                f"{self.arch.time_embed_dim} or {full_width} wide, got "
                f"{sorted(widths)}."
            )

        basis = self.adaln_basis
        mean = self.adaln_mean
        assert basis is not None and mean is not None
        if isinstance(basis, DTensor):
            basis = basis.full_tensor()
            mean = mean.full_tensor()
        if torch.count_nonzero(basis).item() == 0:
            raise ValueError(
                "MiniMax H3 pruned LoRA projection requires adaln_basis and "
                "adaln_mean from the component checkpoint."
            )

        projected = dict(adapter)
        work_device = adapter[a_keys[0]].device
        work_basis = basis.to(device=work_device, dtype=torch.float64)
        work_mean = mean.to(device=work_device, dtype=torch.float64)
        for a_key in a_keys:
            b_key = a_key[: -len("lora_A")] + "lora_B"
            if b_key not in adapter:
                raise ValueError(f"MiniMax H3 AdaLN LoRA is missing {b_key!r}.")
            a = adapter[a_key]
            b = adapter[b_key]
            a64 = a.to(torch.float64)
            b64 = b.to(device=work_device, dtype=torch.float64)
            projected[a_key] = (a64 @ work_basis.T).to(torch.float32)
            projected[a_key[: -len("lora_A")] + "lora_output_offset"] = (
                b64 @ (a64 @ work_mean)
            ).to(torch.float32)

        logger.info(
            "Projected %d MiniMax H3 AdaLN LoRA modules from width %d to %d",
            len(a_keys),
            full_width,
            self.arch.time_embed_dim,
        )
        return projected

    def prepare_adaln_plans(
        self,
        step_timesteps: list[torch.Tensor],
        step_combos: list[frozenset[int]] | None = None,
        exportable: bool = True,
    ) -> torch.Tensor | None:
        """Fill the AdaLN cache for this request before denoising starts.

        Returns the per-step slab slots as a device tensor (None without a
        cache); forward consumes one scalar view per step so it never has to
        match timesteps on device. A prebuilt sidecar only resolves slots; the
        rebuild path needs the model's own timestep embedding so a filled plan
        is bit-identical to what resident adaln_proj weights would have
        produced.

        ``step_combos`` lists, per step, the combined indices (timestep slot
        x 3 + token type) the request's tokens address over the whole
        sequence; the entry layout keeps exactly those. None means all.
        """
        cache = self.adaln_cache
        if cache is None:
            return None
        # Keying costs one D2H sync per plan; compute the keys once and share
        # them between build and resolve.
        keys = [_adaln_plan_key(timesteps) for timesteps in step_timesteps]
        if cache.weight_files is not None:
            cache.build(
                step_timesteps,
                embed=self._adaln_embed,
                keys=keys,
                step_combos=step_combos,
                exportable=exportable,
            )
        elif isinstance(cache, MiniMaxH3AdalnEntryCache):
            cache.ensure_entries(step_timesteps, step_combos=step_combos, keys=keys)
        return cache.resolve_slots(step_timesteps, keys=keys)

    @property
    def adaln_cache(self) -> MiniMaxH3AdalnCache | None:
        """The precomputed AdaLN table, or None (adaln_proj stays resident)."""
        holder = self.__dict__.get("_adaln_cache_holder")
        return holder[0] if holder else None

    @property
    def uses_adaln_step_combos(self) -> bool:
        """Whether prepare_adaln_plans() needs step_combos: only the entry layout keeps a subset."""
        return isinstance(self.adaln_cache, MiniMaxH3AdalnEntryCache)

    def _adaln_embed(self, timesteps: torch.Tensor) -> torch.Tensor:
        out = nn.functional.silu(self.time_embedder(timesteps))
        # 'match' replicates forward's bf16 cast bit-exactly; 'fp32' keeps the
        # embedding in fp32 for the one-time projection.
        if self.adaln_cache.precision == "match":
            out = out.to(_BF16_DTYPE)
        return out

    def prefetch_adaln_plans(
        self,
        step_timesteps: list[torch.Tensor],
        step_combos: list[frozenset[int]] | None = None,
    ) -> bool:
        """Start the online AdaLN build for a request's plans in the background.

        prepare_adaln_plans() later joins it; plans or entries it did not
        cover (or a dropped prefetch) are built there as before. Returns True
        when a background build started.
        """
        cache = self.adaln_cache
        if cache is None or cache.weight_files is None:
            return False
        embedder = next(self.time_embedder.parameters(), None)
        if embedder is None or embedder.device != cache.plan_lengths.device:
            # The DiT is not on the compute device yet (CPU offload moves it per
            # request): the build runs at denoise start instead.
            return False
        keys = [_adaln_plan_key(timesteps) for timesteps in step_timesteps]
        return cache.start_build(
            step_timesteps, embed=self._adaln_embed, keys=keys, step_combos=step_combos
        )

    def spark_attention_host_need(self, rows: int, cu_seqlens_host: tuple[int, ...]) -> int:
        """Host-pool bytes this request's Spark RDMA attention exchange will newly take on this rank (rows: this rank's
        share of the packed sequence; cu_seqlens_host: the packed sequence's (0, live rows, rows)). Closes an exchange
        prepared for another geometry first, as the first attention call would (every rank runs this at the same point
        of the request), so its memory is free again. Counts the exchange whenever its path is configured; the
        per-call admission (check_v2g_route) may still keep a layer off it, in which case the memory stays unused."""
        ulysses_world, _ = get_ulysses_ctx()
        ring_world, _ = get_ring_ctx()
        if not _SPARK_RDMA_ATTENTION or ulysses_world <= 1 or ring_world > 1:
            return 0
        attention = next(
            (
                block.attn
                for block in self.blocks
                if getattr(block.attn, "_attention_backend_enum", None)
                is AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE_A2A
            ),
            None,
        )
        if attention is None:
            return 0
        from ulysses_head_pipeline.hq_sage import runtime as rdma_runtime
        from ulysses_head_pipeline.hq_sage.payload import live_prefix

        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_sp_group,
        )

        used = live_prefix(tuple(cu_seqlens_host), int(cu_seqlens_host[1]))
        return rdma_runtime.release_unless(
            get_sp_group().ulysses_group,
            (rows, attention.num_heads, attention.head_dim),
            used,
            output="e4m3h" if attention._out_proj_takes_head_scaled() else "bf16",
        )

    def validate_lora_layers(self, layer_names: list[str]) -> None:
        if self._adaln_precomputed:
            _reject_adaln_lora(layer_names)

    def validate_weight_update_source(self, *, weights_path: str | None) -> None:
        """Reject a weight update the AdaLN cache cannot follow.

        Runs before any weight is written: cached AdaLN outputs are derived
        from adaln_proj, so an update this cache cannot follow would pair new
        transformer weights with the previous checkpoint's conditioning.
        """
        cache = self.adaln_cache
        if cache is None:
            return
        if cache.weight_files is None:
            raise ValueError(
                "MiniMax H3 is serving a prebuilt AdaLN sidecar "
                "(--minimax-h3-adaln-cache-path), which is built offline from "
                "the startup checkpoint and cannot be regenerated online; "
                "export a sidecar from the new weights and restart, or serve "
                "with --minimax-h3-adaln-online and no sidecar"
            )
        if weights_path is None:
            raise ValueError(
                "MiniMax H3 --minimax-h3-adaln-online rebuilds AdaLN outputs "
                "by streaming adaln_proj from a checkpoint directory, and a "
                "tensor weight update carries no such directory (its "
                "adaln_proj tensors have no resident modules to land in); "
                "use update_weights_from_disk instead"
            )
        if not (
            os.path.isdir(weights_path) and native_adaln_weight_files(weights_path)
        ):
            # The rebuild streams native tensor names; a Diffusers-layout or
            # quantized export would defer a KeyError to the next request.
            raise ValueError(
                "MiniMax H3 --minimax-h3-adaln-online cannot retarget its "
                f"AdaLN rebuild at {weights_path!r} (no native adaln_proj "
                "safetensors there), and rebuilding from the original "
                "checkpoint would serve stale conditioning"
            )

    def refresh_weight_derived_caches(self, *, weights_path: str | None) -> None:
        """Drop cached AdaLN plans after a weight swap; retarget the rebuild.

        Cached plans are weight-derived values; keeping them after an update
        silently serves the previous checkpoint's conditioning.
        """
        cache = self.adaln_cache
        if cache is None:
            return
        # validate_weight_update_source ran before the weights were written and
        # rejected every source this cannot follow; anything else is a broken
        # call order rather than a deployment the cache can degrade through.
        self.validate_weight_update_source(weights_path=weights_path)
        cache.weight_files = native_adaln_weight_files(weights_path)
        cache.invalidate()

    def _can_batch_block_adaln(self) -> bool:
        return (
            self.adaln_cache is None
            and get_tp_world_size() > 1
            and not torch.compiler.is_compiling()
            and not envs.SGLANG_CACHE_DIT_ENABLED
            and not hasattr(self, "_sglang_cache_dit_adapter")
            and not is_layerwise_offloaded_module(self)
            and all(type(block) is MiniMaxH3DiTBlock for block in self.blocks)
        )

    def _validate_tp_config(
        self, *, arch: MiniMaxH3DiTArchConfig, tp_size: int
    ) -> None:
        if tp_size <= 0:
            raise ValueError("TP size must be positive.")
        if arch.num_attention_heads <= 0:
            raise ValueError("num_attention_heads must be positive.")
        if arch.hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if arch.attention_head_dim <= 0:
            raise ValueError("attention_head_dim must be positive.")
        if arch.ffn_hidden_size <= 0:
            raise ValueError("ffn_hidden_size must be positive.")
        for name, value in (
            ("num_attention_heads", arch.num_attention_heads),
            ("hidden_size", arch.hidden_size),
            ("ffn_hidden_size", arch.ffn_hidden_size),
            ("time_embed_hidden_size", arch.time_embed_hidden_size),
            ("adaln_out_features", arch.adaln_out_features),
            ("final_adaln_out_features", arch.final_adaln_out_features),
            ("video_patch_output_dim", arch.latents_dim * math.prod(arch.patch_size)),
            ("audio_patch_output_dim", arch.audio_latents_dim),
        ):
            if value % tp_size:
                raise ValueError(
                    f"MiniMax H3 {name}={value} must be divisible by TP size {tp_size}."
                )

    @staticmethod
    def _validate_sequence_parallel_config(
        *,
        arch: MiniMaxH3DiTArchConfig,
        tp_size: int,
        ulysses_size: int,
        ring_size: int,
    ) -> None:
        if ulysses_size <= 0:
            raise ValueError("MiniMax H3 Ulysses size must be positive.")
        if ring_size <= 0:
            raise ValueError("MiniMax H3 ring size must be positive.")
        local_heads = arch.num_attention_heads // tp_size
        if local_heads % ulysses_size:
            raise ValueError(
                f"MiniMax H3 TP-local heads {local_heads} must be divisible by "
                f"Ulysses size {ulysses_size} (total heads="
                f"{arch.num_attention_heads}, TP={tp_size})."
            )
        # ring never shards heads (only rows), so it has no head-divisibility
        # constraint; the packed sequence alignment constant must still
        # divide the *combined* sequence-parallel size, since ring adds an
        # outer row split on top of Ulysses's inner one (see forward()).
        sp_size = ulysses_size * ring_size
        alignment = minimax_h3_packed_sequence_alignment(ulysses_size)
        if alignment % sp_size:
            raise ValueError(
                "MiniMax H3 packed sequence alignment "
                f"{alignment} must be divisible by "
                f"the combined sequence-parallel size {sp_size} "
                f"(ulysses={ulysses_size} x ring={ring_size}). Choose degrees "
                "whose product divides both the TP-local attention heads and "
                "the packed sequence alignment."
            )

    def __init__(
        self,
        config: MiniMaxH3DiTConfig,
        hf_config: dict[str, Any],
        quant_config: QuantizationConfig | None = None,
        adaln_cache_path: str | None = None,
        adaln_cache_model_variant: str | None = None,
        adaln_weight_files: list[str] | None = None,
        adaln_source_files: list[str] | None = None,
        adaln_plan_width: int = MINIMAX_H3_ADALN_MAX_PLAN_WIDTH,
        adaln_max_plans: int = 64,
        adaln_host_cache_bytes: int = 0,
        adaln_precision: str = "match",
    ) -> None:
        super().__init__(config=config, hf_config=hf_config)
        arch = self.config
        if (
            adaln_cache_path is not None or adaln_weight_files is not None
        ) and _h3_checkpoint_is_quantized(quant_config):
            raise ValueError(
                "MiniMax H3 AdaLN cache requires unquantized checkpoint rows; "
                "online quantization after loading is supported"
            )
        if arch.adaln_curve_grid is not None and (
            adaln_cache_path is not None or adaln_weight_files is not None
        ):
            raise ValueError(
                "MiniMax H3 pruned curve checkpoints cannot use a separate AdaLN cache"
            )
        self._adaln_precomputed = (
            adaln_cache_path is not None or adaln_weight_files is not None
        )
        self.arch = arch
        if arch.checkpoint_uses_diffusers_layout:
            self.preprocess_loaded_state_dict = _diffusers_h3_checkpoint
        self.hidden_size = arch.hidden_size
        self.num_attention_heads = arch.num_attention_heads
        self.num_channels_latents = arch.latents_dim
        tp_size = get_tp_world_size()
        ulysses_size, _ = get_ulysses_ctx()
        self._validate_tp_config(arch=arch, tp_size=tp_size)
        self._validate_sequence_parallel_config(
            arch=arch,
            tp_size=tp_size,
            ulysses_size=ulysses_size,
            ring_size=get_ring_ctx()[0],
        )

        self.video_patch_proj = ColumnParallelLinear(
            arch.latents_dim
            * arch.patch_size[0]
            * arch.patch_size[1]
            * arch.patch_size[2],
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix="video_patch_proj",
        )
        self.audio_patch_proj = ColumnParallelLinear(
            arch.audio_latents_dim,
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_FP32_DTYPE,
            quant_config=None,
            prefix="audio_patch_proj",
        )
        self.condition_proj = ColumnParallelLinear(
            arch.text_dim,
            arch.hidden_size,
            bias=True,
            gather_output=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix="condition_proj",
        )
        if arch.adaln_curve_grid is None:
            self.time_embedder = MiniMaxH3TimeEmbedder(
                arch,
                prefix="time_embedder",
            )
            self.register_parameter("adaln_t_table", None)
        else:
            self.time_embedder = None
            self.adaln_t_table = nn.Parameter(
                torch.empty(
                    arch.adaln_curve_grid,
                    arch.time_embed_dim,
                    dtype=_FP32_DTYPE,
                ),
                requires_grad=False,
            )
        if arch.adaln_affine_input_dim is None:
            self.register_parameter("adaln_basis", None)
            self.register_parameter("adaln_mean", None)
        else:
            self.register_parameter(
                "adaln_basis",
                nn.Parameter(
                    torch.empty(
                        arch.time_embed_dim,
                        arch.adaln_affine_input_dim,
                        dtype=_FP32_DTYPE,
                    ),
                    requires_grad=False,
                ),
            )
            self.register_parameter(
                "adaln_mean",
                nn.Parameter(
                    torch.empty(arch.adaln_affine_input_dim, dtype=_FP32_DTYPE),
                    requires_grad=False,
                ),
            )
        self.rope = MiniMaxH3Rope(arch.rope_inv_freq_len)
        self.token_refiner = MiniMaxH3TokenRefiner(
            arch,
            quant_config,
            prefix="token_refiner",
        )
        self.blocks = nn.ModuleList(
            [
                MiniMaxH3DiTBlock(
                    arch,
                    quant_config,
                    prefix=f"blocks.{index}",
                    use_adaln_cache=self._adaln_precomputed,
                )
                for index in range(arch.num_layers)
            ]
        )
        # Offload the 50-layer DiT stack before token_refiner. Each
        # LayerwiseOffloadManager ends with model.to(device) for leftovers;
        # putting the 2-layer refiner first would copy the full INT8 DiT onto
        # a 24GB card and OOM.
        self.layer_names = ["blocks", "token_refiner.blocks"]
        self.final_layer = MiniMaxH3FinalLayer(
            arch,
            quant_config,
            prefix="final_layer",
            use_adaln_cache=self._adaln_precomputed,
        )
        pdd_heads = envs.SGLANG_DIFFUSION_MINIMAX_H3_PDD_HEADS
        if pdd_heads:
            self.final_layer.load_pdd_fused_heads(pdd_heads)
        # Entry layout: a format-3 sidecar, or the GB10 delivery's direct-entry online
        # build. Either keeps only the (timestep, token type)
        # pairs requests use; the plan slab keeps all of them. A readable
        # sidecar decides; an unreadable one is left to load(), which falls
        # back to the online build (or explains how to export one).
        sidecar_format = None
        if adaln_cache_path is not None:
            try:
                sidecar_format = adaln_sidecar_format(adaln_cache_path)
            except Exception:  # load() reports it on every rank, then falls back
                sidecar_format = None
        if sidecar_format is not None:
            use_entries = sidecar_format == "3"
        else:
            try:
                entry = minimax_h3_adaln_options().entry
            except ValueError:  # load() refuses it on every rank alike
                entry = False
            use_entries = adaln_weight_files is not None and entry
        cache_class = MiniMaxH3AdalnEntryCache if use_entries else MiniMaxH3AdalnCache
        # Kept out of the module tree: the table is derived data that lives on the
        # compute device whatever the DiT's own placement (CPU offload, layerwise
        # offload, FSDP) does with the DiT's parameters and buffers.
        self._adaln_cache_holder = (
            cache_class(
                arch,
                path=adaln_cache_path,
                model_variant=adaln_cache_model_variant,
                weight_files=adaln_weight_files,
                source_files=adaln_source_files,
                max_plans=adaln_max_plans,
                max_plan_width=adaln_plan_width,
                host_cache_bytes=adaln_host_cache_bytes,
                precision=adaln_precision,
            )
            if self._adaln_precomputed
            else None,
        )
        if self.adaln_cache is not None:
            for index, block in enumerate(self.blocks):
                block.adaln_layer_index = index
                block._adaln_cache_ref = (self.adaln_cache,)
        # The block stack's own order and the slot of its handoff chain, kept
        # through anything that later wraps `blocks` (cache-dit's CachedBlocks).
        self._chain_slot = _ChainSlot()
        self._stack_blocks = tuple(self.blocks)
        for index, block in enumerate(self.blocks):
            block._stack_index = index
            block._chain_slot = (self._chain_slot,)
        # Component overrides disappear when the loader context exits. Preserve
        # only that selection; process-wide overrides are resolved at first use.
        self._component_attention_backend_override = (
            claim_deferred_component_attn_backend()
        )
        self._resolved_attention_backend: AttentionBackendEnum | None = None
        self._mark_missing_params_required()
        self._init_spectrum_state()
        self._h3_spectrum_last_audio: torch.Tensor | None = None
        self._h3_spectrum_last_video: torch.Tensor | None = None

    def set_cache_dit_input_preservation(self, enabled: bool) -> None:
        """Stop the blocks from overwriting the input Cache-DiT holds by reference.

        Cache-DiT snapshots the block-stack input to measure its residuals, so a
        block that rewrites its own input in place makes that residual read as
        zero. Only the first gated residual of a block writes the block input;
        the second one operates on a buffer this block just allocated, so it is
        left on the in-place fused path either way.

        The caller owns the lifecycle. It has to be on before Cache-DiT mounts,
        because mounting replaces `blocks` with a wrapper and the real blocks
        stop being reachable by iterating it.
        """
        for block in self.blocks:
            block.preserve_input_for_cache_dit = enabled

    def _h3_spectrum_requested(self, *, sp_ws: int) -> bool:
        """True when this forward should use Spectrum. Off path stays bit-exact."""
        try:
            forward_batch = get_forward_context().forward_batch
        except AssertionError:
            return False
        if forward_batch is None or not forward_batch.enable_spectrum:
            return False
        if sp_ws > 1:
            raise ValueError(
                "MiniMax-H3 Spectrum requires sequence-parallel size 1 so "
                "target audio/video rows stay on one rank. Disable "
                "--enable-spectrum or run without SP / Ulysses / ring."
            )
        return True

    def _h3_spectrum_record_targets(
        self,
        hidden: torch.Tensor,
        audio_pos: torch.Tensor,
        infer_out_pos: torch.Tensor,
        row_start: int,
        row_stop: int,
    ) -> None:
        audio_start, audio_stop, video_stop = target_audio_video_span(
            audio_pos, infer_out_pos
        )
        sliced = local_target_hidden(
            hidden, audio_start, video_stop, row_start, row_stop
        )
        if sliced is None:
            return
        local, _, _ = sliced
        n_audio = audio_stop - audio_start
        cpu_local = local.detach().to(device="cpu", dtype=local.dtype)
        self._h3_spectrum_last_audio = cpu_local[:n_audio].contiguous()
        self._h3_spectrum_last_video = cpu_local[n_audio:].contiguous()
        self.spectrum_record_features(cpu_local)

    def _h3_spectrum_predict_targets(
        self,
        hidden: torch.Tensor,
        audio_pos: torch.Tensor,
        infer_out_pos: torch.Tensor,
        row_start: int,
        row_stop: int,
    ) -> torch.Tensor:
        audio_start, audio_stop, video_stop = target_audio_video_span(
            audio_pos, infer_out_pos
        )
        sliced = local_target_hidden(
            hidden, audio_start, video_stop, row_start, row_stop
        )
        if sliced is None:
            return hidden
        local, local_start, local_stop = sliced
        predicted = self.spectrum_predict_features(
            local.detach().to(device="cpu", dtype=local.dtype)
        )
        predicted = blend_h3_spectrum_prediction(
            predicted,
            n_audio=audio_stop - audio_start,
            last_audio=self._h3_spectrum_last_audio,
            last_video=self._h3_spectrum_last_video,
        )
        hidden[local_start:local_stop].copy_(
            predicted.to(device=hidden.device, dtype=hidden.dtype)
        )
        return hidden

    def _resolve_attention_backend_once(self) -> None:
        if self._resolved_attention_backend is not None:
            return
        selected_backend = (
            get_global_forced_attn_backend()
            or self._component_attention_backend_override
        )
        if selected_backend is None:
            selected_backend = next(
                (
                    module._selected_attention_backend
                    for module in self.modules()
                    if isinstance(module, MiniMaxH3Attention)
                    and module._selected_attention_backend is not None
                ),
                None,
            )
        backend = get_attn_backend(
            self.arch.attention_head_dim,
            _BF16_DTYPE,
            selected_attention_backend=selected_backend,
            attention_requirements=AttentionRequirements(packed_varlen=True),
        )
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module._set_attention_backend(backend)
        self._resolved_attention_backend = backend.get_enum()

    def _mark_missing_params_required(self) -> None:
        for _, param in self.named_parameters():
            # A quant method's create_weights() declares its own policy for scales
            # it can synthesize (weight-only NVFP4 has no input_scale and marks it
            # "ones"); claiming only undeclared params keeps that intact.
            if getattr(param, "missing_param_init", None) is None:
                param.missing_param_init = "error"

    def post_load_weights(self) -> None:
        fp32_param_names = list(_MINIMAX_H3_FP32_PARAM_NAMES_IN_MODEL_ORDER)
        if self.adaln_t_table is not None:
            fp32_param_names = [
                name
                for name in fp32_param_names
                if not name.startswith("time_embedder.")
            ]
            fp32_param_names.append("adaln_t_table")
            if self.adaln_basis is not None:
                fp32_param_names.extend(("adaln_basis", "adaln_mean"))
        for name in fp32_param_names:
            param = self.get_parameter(name)
            if param.dtype != _FP32_DTYPE:
                raise ValueError(
                    f"{name} must stay fp32 after load, got {param.dtype}."
                )
        if self.adaln_t_table is not None:
            for name, param in self.named_parameters():
                if ".adaln_proj.linear." in name and param.dtype != _FP32_DTYPE:
                    raise ValueError(
                        f"{name} must stay fp32 with curve AdaLN, got {param.dtype}."
                    )
        # assign=True loading may re-register this persistent buffer as a parameter
        rope_inv_freq = self.rope.inv_freq
        if rope_inv_freq.dtype != _FP32_DTYPE:
            raise ValueError(
                f"rope.inv_freq must stay fp32 after load, got {rope_inv_freq.dtype}."
            )
        if self.adaln_cache is not None:
            cache = self.adaln_cache.load(
                _adaln_table_device(self.video_patch_proj.weight.device)
            )
            if cache is not self.adaln_cache:
                # Startup agreed on the other layout for the online fallback.
                self._adaln_cache_holder = (cache,)
                for block in self.blocks:
                    block._adaln_cache_ref = (cache,)

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        if self.adaln_t_table is None:
            assert self.time_embedder is not None
            return self.time_embedder(timesteps)

        grid = self.adaln_t_table.shape[0]
        position = timesteps.to(_FP32_DTYPE).clamp(0, 1) * (grid - 1)
        lower = position.floor().clamp(max=grid - 2).to(torch.long)
        fraction = (position - lower).unsqueeze(-1)
        lower_value = self.adaln_t_table.index_select(0, lower)
        upper_value = self.adaln_t_table.index_select(0, lower + 1)
        return torch.lerp(lower_value, upper_value, fraction)

    @staticmethod
    def _pos_ids(pos_info: Any, key: str) -> torch.Tensor:
        if isinstance(pos_info, dict):
            ids = pos_info.get("position_ids")
        else:
            ids = getattr(pos_info, "position_ids", None)
        if ids is None:
            raise ValueError(f"{key}.position_ids is required")
        return ids.view(-1).to(torch.long)

    @staticmethod
    def _psp_field(psp: Any, key: str, field: str) -> Any:
        if isinstance(psp, dict):
            value = psp.get(field)
        else:
            value = getattr(psp, field, None)
        if value is None:
            raise ValueError(f"{key}.{field} is required")
        return value

    @staticmethod
    def _psp_optional_field(psp: Any, field: str) -> Any:
        if isinstance(psp, dict):
            return psp.get(field)
        return getattr(psp, field, None)

    def refine_prompt_embeds(
        self,
        prompt_embeds: torch.Tensor,
        refiner_cu_seqlens: torch.Tensor,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        """Project and refine request-static text conditioning once."""
        self.materialize_mps_non_layer_weights(
            "condition_proj", "token_refiner.final_norm"
        )
        text_len = int(refiner_cu_seqlens[1].item())
        if text_len <= 0 or text_len > int(prompt_embeds.shape[0]):
            raise ValueError(
                "refiner cu_seqlens live text length must be in "
                f"[1, {int(prompt_embeds.shape[0])}], got {text_len}"
            )
        text_rows = prompt_embeds[:text_len].to(device=device, dtype=_BF16_DTYPE)
        true_refiner_cu = torch.stack(
            (
                refiner_cu_seqlens[0],
                refiner_cu_seqlens[1],
                refiner_cu_seqlens[1],
            )
        )
        text_embed, _ = self.condition_proj(text_rows)
        refined = self.token_refiner(
            text_embed,
            cu_seqlens=true_refiner_cu,
            cu_seqlens_host=(0, text_len, text_len),
            max_seqlen=text_len,
        )
        self.release_mps_non_layer_weights("condition_proj", "token_refiner.final_norm")
        return refined

    def build_rope_cache(
        self,
        img_position_ids: torch.Tensor,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build request-static RoPE inputs for this rank's row shard.

        Same 2D row split as forward(): ring first (outer, contiguous
        ring_chunk_len slice), Ulysses second (inner slice within that
        chunk) -- see forward()'s row_start derivation for the identity
        this must stay in sync with.
        """
        self.materialize_mps_non_layer_weights("rope")
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(
                "img_position_ids must be [1, S, 3], got "
                f"{list(img_position_ids.shape)}"
            )
        seq_len = int(img_position_ids.shape[1])
        ulysses_ws, ulysses_rank = get_ulysses_ctx()
        ring_ws, ring_rank = get_ring_ctx()
        sp_ws = ulysses_ws * ring_ws
        if seq_len % sp_ws:
            raise ValueError(
                f"packed seq_len {seq_len} not divisible by the combined "
                f"sequence-parallel world size {sp_ws} "
                f"(ulysses={ulysses_ws} x ring={ring_ws})"
            )
        local_seq_len = seq_len // sp_ws
        ring_chunk_len = local_seq_len * ulysses_ws
        row_start = ring_rank * ring_chunk_len + ulysses_rank * local_seq_len
        rope_freqs = self.rope(
            img_position_ids[:, row_start : row_start + local_seq_len]
        ).to(device)
        result = (
            _rope_cos_sin_cache(rope_freqs, dtype=_BF16_DTYPE),
            torch.arange(
                local_seq_len,
                device=device,
                dtype=torch.long,
            ),
        )
        self.release_mps_non_layer_weights("rope")
        return result

    @eager_on_graph(True)
    def _embed(
        self,
        *,
        x: torch.Tensor,
        audio_x: torch.Tensor,
        text_embeddings_selected: torch.Tensor,
        unique_timesteps: torch.Tensor,
        img_pos: torch.Tensor,
        audio_pos: torch.Tensor,
        text_pos: torch.Tensor,
        refiner_cu_seqlens: torch.Tensor,
        refiner_max_seqlen: int,
        row_start: int,
        row_stop: int,
        device: torch.device,
        refined_prompt_embeds_length: int | torch.Tensor | None = None,
        local_embedding_layout: dict[str, torch.Tensor | int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build embeddings for one contiguous block-stack row shard.

        Returns (decoder_input [S_local, H] bf16, t_emb [M, t_dim] fp32).
        """
        # BCG pads the prompt tensor only to stabilize its input signature.
        # Raw-input callers recover the live length from refiner metadata;
        # request-static refined inputs carry it as a host integer and avoid a
        # per-step device scalar read. Running the refiner at the bucketed M
        # dimension changes GEMM selection and is not bitwise equivalent.
        if refined_prompt_embeds_length is None:
            text_len = int(refiner_cu_seqlens[1].item())
        elif torch.is_tensor(refined_prompt_embeds_length):
            # BCG turns this request-varying host constant into a scalar input
            # so different live lengths can replay one padded-text signature.
            # _embed is an eager graph break, so this value is read outside
            # captured CUDA graphs.
            text_len = int(refined_prompt_embeds_length.item())
        else:
            text_len = int(refined_prompt_embeds_length)
        if text_len <= 0 or text_len > int(text_embeddings_selected.shape[0]):
            raise ValueError(
                "refiner cu_seqlens live text length must be in "
                f"[1, {int(text_embeddings_selected.shape[0])}], got {text_len}"
            )
        text_pos = text_pos[:text_len]
        if refined_prompt_embeds_length is not None:
            text_embed = text_embeddings_selected[:text_len].to(
                device=device, dtype=_BF16_DTYPE
            )
            if int(text_embed.shape[-1]) != self.hidden_size:
                raise ValueError(
                    "refined prompt embeddings must have hidden width "
                    f"{self.hidden_size}, got {int(text_embed.shape[-1])}"
                )
        else:
            text_embed = self.refine_prompt_embeds(
                text_embeddings_selected,
                refiner_cu_seqlens,
                device=device,
            )

        local_seq_len = row_stop - row_start
        trusted_layout = local_embedding_layout is not None
        if trusted_layout:
            used_len = text_len + int(img_pos.numel()) + int(audio_pos.numel())
            local_live_rows = min(max(used_len - row_start, 0), local_seq_len)
            embeddings = torch.empty(
                (local_seq_len, self.hidden_size), device=device, dtype=_BF16_DTYPE
            )
            if local_live_rows < local_seq_len:
                embeddings[local_live_rows:].zero_()
        else:
            # Direct model callers do not provide the serving-time partition
            # contract. Preserve their historical zero-fill/add semantics for
            # sparse or overlapping row maps.
            embeddings = torch.zeros(
                (local_seq_len, self.hidden_size), device=device, dtype=_BF16_DTYPE
            )

        if local_embedding_layout is None:
            text_source_ids = torch.nonzero(
                (text_pos >= row_start) & (text_pos < row_stop),
                as_tuple=False,
            ).view(-1)
            text_row_ids = text_pos.index_select(0, text_source_ids) - row_start
            img_global_ids = img_pos.index_select(
                0,
                torch.nonzero(
                    (img_pos >= row_start) & (img_pos < row_stop),
                    as_tuple=False,
                ).view(-1),
            )
            img_row_ids = img_global_ids - row_start
            audio_global_ids = audio_pos.index_select(
                0,
                torch.nonzero(
                    (audio_pos >= row_start) & (audio_pos < row_stop),
                    as_tuple=False,
                ).view(-1),
            )
            audio_row_ids = audio_global_ids - row_start
        else:
            text_source_start = int(local_embedding_layout["text_source_start"])
            text_source_stop = int(local_embedding_layout["text_source_stop"])
            img_global_ids = local_embedding_layout["img_global_ids"]
            img_row_ids = local_embedding_layout["img_row_ids"]
            audio_global_ids = local_embedding_layout["audio_global_ids"]
            audio_row_ids = local_embedding_layout["audio_row_ids"]

        write_rows = embeddings.index_copy_ if trusted_layout else embeddings.index_add_
        if trusted_layout:
            text_rows = text_source_stop - text_source_start
            if text_rows:
                embeddings[:text_rows].copy_(
                    text_embed[text_source_start:text_source_stop]
                )
        elif text_row_ids.numel():
            write_rows(
                0,
                text_row_ids,
                text_embed.index_select(0, text_source_ids).to(_BF16_DTYPE),
            )

        # latent embedders stay fp32; only rows owned by this SP rank are
        # projected, then cast during scattering into the bf16 sequence
        if img_row_ids.numel():
            x_rows = (
                x.view(-1, x.shape[-1]).index_select(0, img_global_ids).to(_FP32_DTYPE)
            )
            video_embed, _ = self.video_patch_proj(x_rows)
            write_rows(
                0,
                img_row_ids,
                video_embed.to(_BF16_DTYPE),
            )

        if audio_row_ids.numel():
            audio_rows = (
                audio_x.view(-1, audio_x.shape[-1])
                .index_select(0, audio_global_ids)
                .to(_FP32_DTYPE)
            )
            audio_embed, _ = self.audio_patch_proj(audio_rows)
            write_rows(
                0,
                audio_row_ids,
                audio_embed.to(_BF16_DTYPE),
            )

        t_emb = self._time_embedding(unique_timesteps)
        return embeddings, t_emb

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Packed inference forward.

        Keyword names follow the checkpoint's serving contract.
        Returns `(video_logits, audio_logits)` from rows selected by
        `img_pos_for_infer_output_info` and `audio_pos_info`, with condition
        rows zeroed by update masks.
        """
        # Strict keyword contract: refuse any kwarg forward does not consume.
        unexpected = sorted(set(kwargs) - _FORWARD_SUPPORTED_KWARGS)
        if unexpected:
            raise TypeError(
                "MiniMaxH3DiTModel.forward received unexpected kwargs: "
                f"{unexpected}; supported kwargs: "
                f"{sorted(_FORWARD_SUPPORTED_KWARGS)}"
            )

        x = _required_kwarg(kwargs, "x")
        audio_x = _required_kwarg(kwargs, "audio_x")
        img_position_ids = _required_kwarg(kwargs, "img_position_ids")
        unique_timesteps = _required_kwarg(kwargs, "unique_timesteps")
        inverse_indices = (
            _required_kwarg(kwargs, "inverse_indices").view(-1).to(torch.long)
        )
        update_mask = _required_kwarg(kwargs, "update_mask")
        subblock_sparse_query_block_mask = kwargs.get(
            "subblock_sparse_query_block_mask"
        )
        block_token_tags = kwargs.get("block_token_tags")
        token_tags = kwargs.get("token_tags")
        if block_token_tags is None:
            token_tags = _required_kwarg(kwargs, "token_tags").view(-1).to(torch.long)
        else:
            block_token_tags = block_token_tags.view(-1).to(torch.long)
            token_tags = None
        skip_mask_out_condition = bool(kwargs.get("skip_mask_out_condition", False))

        text_selected = _required_kwarg(kwargs, "prompt_embeds")

        img_pos = self._pos_ids(_required_kwarg(kwargs, "img_pos_info"), "img_pos_info")
        audio_pos = self._pos_ids(
            _required_kwarg(kwargs, "audio_pos_info"), "audio_pos_info"
        )
        text_pos = self._pos_ids(
            _required_kwarg(kwargs, "text_pos_info"),
            "text_pos_info",
        )
        infer_out_pos = self._pos_ids(
            _required_kwarg(kwargs, "img_pos_for_infer_output_info"),
            "img_pos_for_infer_output_info",
        )

        psp = _required_kwarg(kwargs, "packed_seq_params")
        cu_seqlens = self._psp_field(psp, "packed_seq_params", "cu_seqlens_q").to(
            torch.int32
        )
        raw_cu_seqlens_host = self._psp_optional_field(psp, "cu_seqlens_q_host")
        cu_seqlens_host = tuple(
            int(value)
            for value in (
                cu_seqlens.tolist()
                if raw_cu_seqlens_host is None
                else raw_cu_seqlens_host
            )
        )
        # max_seqlen_q is set to cu_seqlens[1] (`used`, the real/non-padding
        # row count) by construction -- already a plain host int here, so
        # ring can reuse it as real_seq_len below with no new device sync.
        max_seqlen = int(self._psp_field(psp, "packed_seq_params", "max_seqlen_q"))
        refiner_psp = _required_kwarg(kwargs, "refiner_packed_seq_params")
        refiner_cu = self._psp_field(
            refiner_psp, "refiner_packed_seq_params", "cu_seqlens_q"
        ).to(torch.int32)
        refiner_max = int(
            self._psp_field(refiner_psp, "refiner_packed_seq_params", "max_seqlen_q")
        )

        if x.dim() != 3 or x.shape[0] != 1:
            raise ValueError(f"x must be [1, S, C], got {list(x.shape)}")
        seq_len = int(x.shape[1])
        if token_tags is not None and token_tags.shape[0] != seq_len:
            raise ValueError(
                "token_tags must cover the full packed sequence "
                f"({seq_len}), got {token_tags.shape[0]}."
            )
        if inverse_indices.shape[0] != seq_len:
            raise ValueError(
                f"inverse_indices must be [{seq_len}], got {list(inverse_indices.shape)}"
            )
        device = x.device
        if subblock_sparse_query_block_mask is not None and not isinstance(
            subblock_sparse_query_block_mask, torch.Tensor
        ):
            raise ValueError("subblock_sparse_query_block_mask must be a tensor")
        self._resolve_attention_backend_once()

        # Row split is 2D: ring first (an outer, contiguous ring_chunk_len
        # slice of the packed sequence), Ulysses second (an inner slice
        # within this rank's ring chunk). Only Ulysses shards heads inside
        # attention -- ring instead ring-rotates each rank's local KV chunk
        # and online-softmax merges partial outputs (see
        # _minimax_h3_attention_core_impl), so it has no head constraint.
        ulysses_ws, ulysses_rank = get_ulysses_ctx()
        ring_ws, ring_rank = get_ring_ctx()
        sp_ws = ulysses_ws * ring_ws
        local_seq_len = seq_len
        if sp_ws > 1:
            if seq_len % sp_ws:
                raise ValueError(
                    f"packed seq_len {seq_len} not divisible by the combined "
                    f"sequence-parallel world size {sp_ws} "
                    f"(ulysses={ulysses_ws} x ring={ring_ws})"
                )
            local_heads = self.num_attention_heads // get_tp_world_size()
            if local_heads % ulysses_ws:
                raise ValueError(
                    f"TP-local heads {local_heads} not divisible by Ulysses "
                    f"world size {ulysses_ws} (total heads="
                    f"{self.num_attention_heads}, TP={get_tp_world_size()})"
                )
            local_seq_len = seq_len // sp_ws
        ring_chunk_len = local_seq_len * ulysses_ws
        row_start = ring_rank * ring_chunk_len + ulysses_rank * local_seq_len
        row_stop = row_start + local_seq_len

        # RoPE and latent projections are row-local before Ulysses exchanges
        # sequence for heads inside attention. Serving normally prepares the
        # request-static cache once; direct model callers use this fallback.
        rope_cache = kwargs.get("rope_cache")
        if rope_cache is None:
            self.materialize_mps_non_layer_weights("rope")
            rope_freqs = self.rope(img_position_ids[:, row_start:row_stop]).to(device)
            rope_cache = (
                _rope_cos_sin_cache(rope_freqs, dtype=_BF16_DTYPE),
                torch.arange(
                    local_seq_len,
                    device=device,
                    dtype=torch.long,
                ),
            )
            self.release_mps_non_layer_weights("rope")
        self.materialize_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
        img_pos = img_pos.to(device)
        audio_pos = audio_pos.to(device)
        text_pos = text_pos.to(device)

        decoder_input, t_emb = self._embed(
            x=x,
            audio_x=audio_x,
            text_embeddings_selected=text_selected,
            unique_timesteps=unique_timesteps.view(-1).to(device),
            img_pos=img_pos,
            audio_pos=audio_pos,
            text_pos=text_pos,
            refiner_cu_seqlens=refiner_cu.to(device),
            refiner_max_seqlen=refiner_max,
            row_start=row_start,
            row_stop=row_stop,
            device=device,
            refined_prompt_embeds_length=kwargs.get("refined_prompt_embeds_length"),
            local_embedding_layout=kwargs.get("local_embedding_layout"),
        )
        self.release_mps_non_layer_weights(*_MPS_EMBED_WEIGHT_PREFIXES)
        # request-step AdaLN input shared by all blocks
        adaln_input = (
            t_emb
            if self.adaln_t_table is not None
            else nn.functional.silu(t_emb).to(_BF16_DTYPE)
        )
        inverse_indices = inverse_indices.to(device)
        block_inverse = inverse_indices[row_start:row_stop]
        if block_token_tags is None:
            assert token_tags is not None
            token_tags = token_tags.to(device)
            block_token_tags = token_tags[row_start:row_stop].clamp(min=0)
        else:
            block_token_tags = block_token_tags.to(device)
            if block_token_tags.shape[0] != local_seq_len:
                raise ValueError(
                    "block_token_tags must cover the rank-local packed sequence "
                    f"({local_seq_len}), got {block_token_tags.shape[0]}."
                )
        block_combined = kwargs.get("block_combined_indices")
        if block_combined is None:
            block_combined = torch.add(
                block_token_tags,
                block_inverse,
                alpha=MINIMAX_H3_ADALN_MODALITY_NUM,
            )

        hidden = decoder_input
        cu_seqlens = cu_seqlens.to(device)
        spectrum_on = self._h3_spectrum_requested(sp_ws=sp_ws)
        run_transformer_blocks = self.begin_spectrum_step() if spectrum_on else True
        if spectrum_on:
            try:
                timestep = get_forward_context().current_timestep
            except AssertionError:
                timestep = None
            if timestep == 0:
                self._h3_spectrum_last_audio = None
                self._h3_spectrum_last_video = None
        block_adaln_params = None
        adaln_cache_plan_index = None
        # Skip-step forecasts still run embed + final_layer. Do not touch
        # per-block AdaLN or the 50-layer stack — that is what lets Spectrum
        # coexist with DiT layerwise offload.
        if run_transformer_blocks:
            if self.adaln_cache is not None:
                # prepare_adaln_plans resolved the slot on the host; the device
                # lookup remains for callers that drive forward() directly.
                adaln_cache_plan_index = kwargs.get("adaln_cache_slot")
                if adaln_cache_plan_index is None:
                    if isinstance(self.adaln_cache, MiniMaxH3AdalnEntryCache):
                        # Found by timesteps alone, a plan may lack the (timestep,
                        # token type) pairs this call's rows use: they would read
                        # the zero row.
                        raise ValueError(
                            "MiniMax H3 AdaLN entry layout: forward() needs the "
                            "adaln_cache_slot that prepare_adaln_plans() returns (the "
                            "layout keeps only the pairs a prepared request uses)"
                        )
                    adaln_cache_plan_index = self.adaln_cache.lookup(
                        unique_timesteps.view(-1).to(device)
                    )
                # Cache-DiT forwards one set of kwargs to every cached block, so
                # each block reads its own row of this step's slab by index.
                self.adaln_cache.begin_step(
                    cache_plan_index=adaln_cache_plan_index,
                    num_timesteps=adaln_input.shape[0],
                )
            elif self._can_batch_block_adaln():
                local_adaln = torch.stack(
                    [
                        block.adaln_proj.project_local(adaln_input)
                        for block in self.blocks
                    ]
                )
                gathered_adaln = tensor_model_parallel_all_gather(local_adaln)
                block_adaln_params = tuple(
                    block.adaln_proj.split_output(output)
                    for block, output in zip(self.blocks, gathered_adaln)
                )
            # With sequence parallelism, shard rows across the group for the
            # block stack. Attention trades sequence for heads internally
            # (Ulysses) and/or ring-rotates KV across ring ranks; everything
            # else, including the final layer, is row-local. Only the narrow
            # video/audio logits are gathered after the final layer.
            stack = self._stack_blocks
            self._chain_slot.chain = (
                _BlockChain(stack, block_adaln_params)
                if all(type(block) is MiniMaxH3DiTBlock for block in stack)
                else None
            )
            try:
                for index, block in enumerate(self.blocks):
                    hidden = block(
                        hidden,
                        adaln_input=adaln_input,
                        combined_indices=block_combined,
                        rope_cache=rope_cache,
                        cu_seqlens=cu_seqlens,
                        cu_seqlens_host=cu_seqlens_host,
                        max_seqlen=max_seqlen,
                        subblock_sparse_query_block_mask=subblock_sparse_query_block_mask,
                        ulysses_active=ulysses_ws > 1,
                        ring_active=ring_ws > 1,
                        adaln_params=(
                            None
                            if block_adaln_params is None
                            else block_adaln_params[index]
                        ),
                    )
            finally:
                self._chain_slot.chain = None
            if spectrum_on:
                self._h3_spectrum_record_targets(
                    hidden, audio_pos, infer_out_pos, row_start, row_stop
                )
        elif spectrum_on:
            hidden = self._h3_spectrum_predict_targets(
                hidden, audio_pos, infer_out_pos, row_start, row_stop
            )
        if self.adaln_cache is not None and adaln_cache_plan_index is None:
            adaln_cache_plan_index = kwargs.get("adaln_cache_slot")
            if adaln_cache_plan_index is None:
                adaln_cache_plan_index = self.adaln_cache.lookup(
                    unique_timesteps.view(-1).to(device)
                )
        self.materialize_mps_non_layer_weights("final_layer")
        video_logits, audio_logits = self.final_layer(
            hidden,
            adaln_input=adaln_input,
            inverse_indices=block_inverse,
            adaln_params=(
                None
                if adaln_cache_plan_index is None
                else self.adaln_cache.final(
                    adaln_cache_plan_index,
                    adaln_input.shape[0],
                )
            ),
        )
        self.release_mps_non_layer_weights("final_layer")
        if sp_ws > 1:
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_sp_group,
            )

            from sglang.multimodal_gen.runtime.distributed.spark_collectives import (
                nccl_free,
                spark_all_gather,
            )

            video_width = video_logits.shape[-1]
            rows = torch.cat((video_logits, audio_logits), dim=-1)
            if nccl_free():
                logits = spark_all_gather(get_sp_group(), rows)
            else:
                logits = get_sp_group().all_gather(rows, dim=0)
            video_logits, audio_logits = logits.split(
                (video_width, logits.shape[-1] - video_width), dim=-1
            )

        # Preserve the full-row output GEMM (and therefore its numerical
        # contract), but defer TP column gathers until after dead text/padding
        # rows have been removed. For hybrid TP+Ulysses, the preceding SP row
        # gather also carries only the TP-local output width.
        video_logits = video_logits.index_select(0, infer_out_pos.to(device))
        audio_logits = audio_logits.index_select(0, audio_pos.to(device))
        if get_tp_world_size() > 1:
            video_logits = tensor_model_parallel_all_gather(video_logits)
            audio_logits = tensor_model_parallel_all_gather(audio_logits)
        if not skip_mask_out_condition:
            update_mask = update_mask.view(-1).to(device)
            if update_mask.shape[0] != video_logits.shape[0]:
                raise ValueError(
                    "update_mask length mismatch: "
                    f"{update_mask.shape[0]} != {video_logits.shape[0]}"
                )
            video_logits = video_logits * update_mask.unsqueeze(-1)
            # Audio has no condition rows in the supported tasks, so its
            # derived update mask is all ones. Honor an explicit mask when
            # provided.
            update_audio_mask = kwargs.get("update_audio_mask")
            if update_audio_mask is not None:
                audio_logits = audio_logits * update_audio_mask.view(-1).unsqueeze(-1)
        return video_logits, audio_logits


EntryClass = MiniMaxH3DiTModel

__all__ = [
    "MINIMAX_H3_FP32_BUFFER_NAMES",
    "MINIMAX_H3_FP32_PARAM_NAMES",
    "MiniMaxH3DiTModel",
    "_qkv_scale_block_rows",
    "_reorder_grouped_qkv_to_qkv",
]
