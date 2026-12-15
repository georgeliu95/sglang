from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)


_HEAD_DIM = 128
_ROPE_DIM = 96
_CHUNK_TOKENS = 256


@cache_once
def qknorm_rope_sage_pack_module() -> Module:
    use_pdl = is_arch_support_pdl()
    args = make_cpp_args(use_pdl)
    return load_jit(
        "qknorm_rope_sage_pack_bf16",
        *args,
        cuda_files=["diffusion/qknorm_rope_sage_pack.cuh"],
        cuda_wrappers=[
            (
                "kv_stats_and_q_boundary",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::kv_stats_and_q_boundary",
            ),
            (
                "kv_stats_and_q_boundary_partition",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::kv_stats_and_q_boundary_partition",
            ),
            (
                "kv_stats_from_v_partials_and_q_boundary",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::kv_stats_from_v_partials_and_q_boundary",
            ),
            (
                "kv_stats_from_v_partials_and_q_boundary_partition",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::kv_stats_from_v_partials_and_q_boundary_partition",
            ),
            (
                "q_interior_pack",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::q_interior_pack",
            ),
            (
                "q_interior_pack_partition",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::q_interior_pack_partition",
            ),
            (
                "finalize_and_pack_q_boundary",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::finalize_and_pack_q_boundary",
            ),
            (
                "finalize_and_pack_q_boundary_partition",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::finalize_and_pack_q_boundary_partition",
            ),
            (
                "quant_kv_fused_band",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::quant_kv_fused_band",
            ),
            (
                "quant_kv_fused_band_partition",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::quant_kv_fused_band_partition",
            ),
            (
                "gather_final_band_quant_fp8",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::gather_final_band_quant_fp8",
            ),
            (
                "gather_all_bands_quant_fp8",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::gather_all_bands_quant_fp8",
            ),
            (
                "wire_to_cake",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::wire_to_cake",
            ),
            (
                "wire_to_cake_partition",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::wire_to_cake_partition",
            ),
            (
                "wire_to_cake_pool",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::wire_to_cake_pool",
            ),
            (
                "wire_to_cake_pool_partition",
                f"qknorm_rope_sage_pack::QKNormRopeSagePackOps<{args}>::wire_to_cake_pool_partition",
            ),
        ],
    )


@cache_once
def try_qknorm_rope_sage_pack_module() -> Module | None:
    """Resolve and cache the fused JIT module, returning None on build/load failure."""
    try:
        return qknorm_rope_sage_pack_module()
    except Exception as exc:
        logger.warning(
            "Failed to load fused QKNorm+RoPE+Sage JIT module (%s); "
            "using unfused QKNorm+RoPE and FlashInfer Sage packing",
            exc,
        )
        return None


def can_use_qknorm_rope_sage_pack(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> bool:
    if torch.version.hip is not None or torch.compiler.is_compiling():
        return False
    if not (
        q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and q.device == k.device == v.device == q_weight.device == k_weight.device == cos_sin_cache.device == positions.device
        and q.dtype == k.dtype == v.dtype == q_weight.dtype == k_weight.dtype == cos_sin_cache.dtype == torch.bfloat16
        and q.ndim == 3
        and q.shape == k.shape == v.shape
        and q.shape[0] > 0
        and q.shape[1] > 0
        and q.shape[2] == _HEAD_DIM
        and q_weight.shape == (_HEAD_DIM,)
        and k_weight.shape == (_HEAD_DIM,)
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.shape[1] == _ROPE_DIM
        and cos_sin_cache.is_contiguous()
        and positions.ndim == 1
        and positions.shape[0] == q.shape[0]
        and positions.is_contiguous()
        and positions.dtype in (torch.int32, torch.int64)
    ):
        return False
    for tensor in (q, k, v):
        if (
            tensor.stride(-1) != 1
            or tensor.data_ptr() % 16 != 0
            or tensor.stride(0) % 8 != 0
            or tensor.stride(1) % 8 != 0
        ):
            return False
    return (
        q_weight.data_ptr() % 16 == 0
        and k_weight.data_ptr() % 16 == 0
        and cos_sin_cache.data_ptr() % 16 == 0
    )


def chunk_count(shard: int) -> int:
    return (shard + _CHUNK_TOKENS - 1) // _CHUNK_TOKENS
