# SPDX-License-Identifier: Apache-2.0
"""SM120 CAKE SSA using the native H3 schedule and modality-aware routing."""

import os

import torch
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.sage_sm120 import (
    load_quantize_sage_qkv_sm120,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    SubBlockSparseAttentionBackend,
    SubBlockSparseAttentionImpl,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


def _quantize_sage_kv_with_stats(k, v, k_sum, v_amax):
    """FlashInfer's quantize_sage_kv_sm120 on BHSD views with the K column sums / V column abs-max [1, H, D] given (the
    QKV epilogue's, over the live rows), so its statistics kernels do not run: k_mean = bf16(k_sum / S) and v_scale =
    max(v_amax, 1e-7) / 2.25 as its finalize kernel computes them, then its _quantize_sage_kv_kernel."""
    import sys

    import triton

    module = sys.modules[load_quantize_sage_qkv_sm120().__module__]
    batch, heads, seqlen_k, head_dim = k.shape
    padded = triton.cdiv(seqlen_k, module.SAGE_K_BLOCK_SIZE) * module.SAGE_K_BLOCK_SIZE
    blocks = padded // module.SAGE_K_BLOCK_SIZE
    k_int8 = torch.empty(tuple(k.shape), dtype=torch.int8, device=k.device)
    v_fp8 = torch.empty((batch, heads, head_dim, padded), dtype=torch.float8_e4m3fn, device=k.device)
    k_scale = torch.empty((batch, heads, blocks), dtype=torch.float32, device=k.device)
    k_mean = (k_sum.float() / seqlen_k).to(torch.bfloat16).contiguous()
    v_scale = (v_amax.float().clamp_min(1.0e-7) / module.SAGE_V_SCALE_MAX).contiguous()
    module._quantize_sage_kv_kernel[(blocks, heads, batch)](
        k, v, k_mean, v_scale, k_int8, v_fp8, k_scale,
        k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
        k_mean.stride(0), k_mean.stride(1), v_scale.stride(0), v_scale.stride(1),
        k_int8.stride(0), k_int8.stride(1), k_int8.stride(2), v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2),
        k_scale.stride(0), k_scale.stride(1), seqlen_k, batch,
        HEAD_DIM=head_dim, BLOCK_SIZE=module.SAGE_K_BLOCK_SIZE, num_warps=8,
    )
    return k_int8, v_fp8, k_scale, v_scale


class SubBlockSparseSageAttentionSM120Backend(SubBlockSparseAttentionBackend):
    @staticmethod
    def get_enum():
        return AttentionBackendEnum.SUBBLOCK_SPARSE_ATTN_SM120_SAGE

    @staticmethod
    def get_impl_cls():
        return SubBlockSparseSageAttentionSM120Impl


class SubBlockSparseSageAttentionSM120Impl(SubBlockSparseAttentionImpl):
    def _sparse_ready(self, q: torch.Tensor, k: torch.Tensor) -> bool:
        """Select CAKE compute; its schedule controls dense versus sparse blocks."""
        return (
            self.layer_enabled
            and q.dtype == torch.bfloat16
            and k.shape[-3] >= self.schedule.min_seq_len
            and not self.causal
        )

    def sparse_attention_e4m3(self, q, k, v, *, sparse_query_block_mask, out_e4m3, kv_stats=None) -> torch.Tensor:
        """The direct path with the attention epilogue writing E4M3 rows (gb10_sage_cake_attn's out_e4m3 = (table,
        shard)) instead of BF16; returns the V scales [1, H, 128] the epilogue scaled each head with. kv_stats = (K
        column sums, V column abs-max) [1, H, D] over these rows replace the quantizer's own statistics pass."""
        import sys

        from .subblock_sparse_attn_sm120_sage_a2a import _SparseSageA2ACompute

        if kv_stats is None:
            qi, ki, vf, qs, ks, vs = load_quantize_sage_qkv_sm120()(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            )
        else:
            module = sys.modules[load_quantize_sage_qkv_sm120().__module__]
            qi, qs = module.quantize_sage_q_sm120(q.transpose(1, 2))
            ki, vf, ks, vs = _quantize_sage_kv_with_stats(k.transpose(1, 2), v.transpose(1, 2), *kv_stats)
        _SparseSageA2ACompute(
            self.schedule, sparse_query_block_mask, self.layer_enabled
        ).attend_cake(
            cq=qi, ck=ki, cv=vf, cqs=qs, cks=ks, v_scale=vs, out=None,
            softmax_scale=self.softmax_scale, out_e4m3=out_e4m3,
        )
        return vs

    def _sparse_attention(self, q, k, v, sparse_query_block_mask=None, out=None):
        from .subblock_sparse_attn_sm120_sage_a2a import _SparseSageA2ACompute

        if q.is_cuda and os.environ.get("SGLANG_DIFFUSION_H3_SAGE_FUSED_PREPOST", "1") != "0":
            # The quantizer reads strided BHSD views (head dim contiguous) and already writes CAKE's operand layout,
            # so neither the BHSD copies nor the NHD round trip + pack_cake_operands are needed: same bytes.
            qi, ki, vf, qs, ks, vs = load_quantize_sage_qkv_sm120()(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            )
            # write_cake_output stores flat indices: it needs a contiguous [B, S, H, D] destination.
            target = out if out is not None and out.is_contiguous() else torch.empty_like(q)
            _SparseSageA2ACompute(
                self.schedule, sparse_query_block_mask, self.layer_enabled
            ).attend_cake(
                cq=qi, ck=ki, cv=vf, cqs=qs, cks=ks, v_scale=vs, out=target,
                softmax_scale=self.softmax_scale,
            )
            if out is not None and target is not out:
                out.copy_(target)
            return out if out is not None else target
        operands = load_quantize_sage_qkv_sm120()(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
        )
        qi, ki, vf, qs, ks, vs = operands
        if out is None:
            out = torch.empty_like(q)
        _SparseSageA2ACompute(
            self.schedule, sparse_query_block_mask, self.layer_enabled
        )(
            q_int8=qi.transpose(1, 2).contiguous(),
            k_int8=ki.transpose(1, 2).contiguous(),
            v_fp8=vf.transpose(1, 2).contiguous(),
            q_scale=qs,
            k_scale=ks,
            v_scale=vs,
            out=out,
            used_sequence=q.shape[1],
            global_sequence=q.shape[1],
            softmax_scale=self.softmax_scale,
            output_dtype=q.dtype,
        )
        return out
