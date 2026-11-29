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

    def sparse_attention_e4m3(self, q, k, v, *, sparse_query_block_mask, out_e4m3) -> torch.Tensor:
        """The direct path with the attention epilogue writing E4M3 rows (gb10_sage_cake_attn's out_e4m3 = (table,
        shard)) instead of BF16; returns the V scales [1, H, 128] the epilogue scaled each head with."""
        from .subblock_sparse_attn_sm120_sage_a2a import _SparseSageA2ACompute

        qi, ki, vf, qs, ks, vs = load_quantize_sage_qkv_sm120()(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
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
