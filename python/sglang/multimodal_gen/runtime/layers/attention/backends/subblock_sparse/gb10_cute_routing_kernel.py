# SPDX-License-Identifier: Apache-2.0
"""CuTeDSL SM121 sub-block sparse score and fused score+top-k kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.nvgpu import cpasync, warp

_NEG = -1e30
_LN2 = 0.6931471805599453


class CuteScoreKernel:
    """Q-resident, K-TMA-pipelined BF16 score kernel with 1-stage warp-register 4x4 LSE."""

    def __init__(self, split_n: int = 1, out_dtype=cutlass.Float32):
        self.bm = 64
        self.bn = 64
        self.d = 128
        self.k_stages = 2
        self.warps_m = 2
        self.warps_n = 2
        self.split_n = split_n
        self.mma_warps = 4
        self.threads = 160
        self.dtype = cutlass.BFloat16
        self.acc_dtype = cutlass.Float32
        self.out_dtype = out_dtype

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mO: cute.Tensor,
        m_valid: cutlass.Int32,
        n_valid: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        op = warp.MmaF16BF16Op(self.dtype, self.acc_dtype, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.warps_m, self.warps_n, 1)),
            permutation_mnk=(self.warps_m * 16, self.warps_n * 16, 16),
        )
        q_layout = utils.LayoutEnum.from_tensor(mQ)
        k_layout = utils.LayoutEnum.from_tensor(mK)
        q_smem_layout = sm90_utils.make_smem_layout_a(
            q_layout, (self.bm, self.bn, self.d), self.dtype, 1
        )
        k_smem_layout = sm90_utils.make_smem_layout_b(
            k_layout, (self.bm, self.bn, self.d), self.dtype, self.k_stages
        )
        q_smem_1 = cute.slice_(q_smem_layout, (None, None, 0))
        k_smem_1 = cute.slice_(k_smem_layout, (None, None, 0))
        tma_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_q, tma_tensor_q = cpasync.make_tiled_tma_atom(
            tma_op, mQ, q_smem_1, (self.bm, self.d)
        )
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            tma_op, mK, k_smem_1, (self.bn, self.d)
        )
        smem_elems = max(cute.cosize(q_smem_layout), cute.cosize(k_smem_layout))

        @cute.struct
        class SharedStorage:
            q_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            k_mbar: cute.struct.MemRange[cutlass.Int64, self.k_stages * 2]
            buf: cute.struct.Align[cute.struct.MemRange[self.dtype, smem_elems], 1024]

        self.shared_storage = SharedStorage
        grid_m = (mQ.shape[0] + self.bm - 1) // self.bm
        grid_l = mQ.shape[2]
        n_tiles = (mK.shape[0] + self.bn - 1) // self.bn
        self.kernel(
            tma_atom_q, tma_tensor_q, tma_atom_k, tma_tensor_k, mO,
            q_smem_layout, k_smem_layout, tiled_mma, m_valid, n_valid, n_tiles,
        ).launch(
            grid=(grid_m, grid_l, self.split_n),
            block=(self.threads, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mK: cute.Tensor,
        mO: cute.Tensor,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        m_valid: cutlass.Int32,
        n_valid: cutlass.Int32,
        n_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, head_l, split_id = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % 32
        tiles_per_split = (n_tiles + self.split_n - 1) // self.split_n
        n_start = split_id * tiles_per_split
        n_end = n_start + tiles_per_split
        if n_end > n_tiles:
            n_end = n_tiles
        local_n_tiles = n_end - n_start
        if local_n_tiles < 0:
            local_n_tiles = 0

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sQ = storage.buf.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        sK = storage.buf.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        q_bytes = cute.size_in_bytes(self.dtype, cute.slice_(q_smem_layout, (None, None, 0)))
        k_bytes = cute.size_in_bytes(self.dtype, cute.slice_(k_smem_layout, (None, None, 0)))
        cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
        q_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mma_warps),
            tx_count=q_bytes,
            barrier_storage=storage.q_mbar.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
        )
        k_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=self.k_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mma_warps),
            tx_count=k_bytes,
            barrier_storage=storage.k_mbar.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
        )
        gQ = cute.local_tile(mQ, (self.bm, self.d), (None, None, None))[(None, None, m_tile, None, head_l)]
        gK = cute.local_tile(mK, (self.bn, self.d), (None, None, None))[(None, None, None, 0, head_l)]
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_atom_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2), cute.group_modes(gQ, 0, 2)
        )
        tKsK, tKgK = cpasync.tma_partition(
            tma_atom_k, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gK, 0, 2)
        )

        if warp_idx == self.mma_warps:
            if lane_idx == 0:
                q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                q_pipe.producer_acquire(q_prod)
                cute.copy(tma_atom_q, tQgQ[(None, 0)], tQsQ[(None, 0)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))
                q_prod.advance()
                q_pipe.producer_tail(q_prod)
                k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages)
                for nt in range(local_n_tiles):
                    k_pipe.producer_acquire(k_prod)
                    cute.copy(
                        tma_atom_k, tKgK[(None, n_start + nt)], tKsK[(None, k_prod.index)],
                        tma_bar_ptr=k_pipe.producer_get_barrier(k_prod),
                    )
                    k_prod.advance()
                k_pipe.producer_tail(k_prod)
        else:
            q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            k_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages)
            thr_mma = tiled_mma.get_slice(tidx)
            tCsQ = thr_mma.partition_A(sQ)
            tCsK = thr_mma.partition_B(sK)
            tCrQ = tiled_mma.make_fragment_A(tCsQ[None, None, None, 0])
            tCrK = tiled_mma.make_fragment_B(tCsK[None, None, None, 0])
            acc_shape = thr_mma.partition_C(cute.make_identity_tensor((self.bm, self.bn))).shape[:3]
            acc = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
            atom_ld = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), self.dtype)
            s2r_q = cute.make_tiled_copy_A(atom_ld, tiled_mma)
            s2r_k = cute.make_tiled_copy_B(atom_ld, tiled_mma)
            thr_ld_q = s2r_q.get_slice(tidx)
            thr_ld_k = s2r_k.get_slice(tidx)
            tCsQ_v = thr_ld_q.partition_S(sQ)
            tCrQ_v = thr_ld_q.retile(tCrQ)
            tCsK_v = thr_ld_k.partition_S(sK)
            tCrK_v = thr_ld_k.retile(tCrK)

            q_pipe.consumer_wait(q_cons)
            num_k = cute.size(tCrQ, mode=[2])
            for kb in cutlass.range_constexpr(num_k):
                cute.copy(s2r_q, tCsQ_v[None, None, kb, 0], tCrQ_v[None, None, kb])
            # Order generic-proxy ldmatrix reads before async-proxy TMA reuses shared memory.
            cute.arch.fence_view_async_shared()
            q_pipe.consumer_release(q_cons)

            c_id = thr_mma.partition_C(cute.make_identity_tensor((self.bm, self.bn)))
            m_base = m_tile * self.bm
            mout = mO.shape[0]
            nout = mO.shape[1]
            num_m = cute.size(acc, mode=[1])
            num_n = cute.size(acc, mode=[2])
            neg = cutlass.Float32(_NEG)
            half_neg = cutlass.Float32(_NEG * 0.5)
            ln2 = cutlass.Float32(_LN2)
            is_writer = (lane_idx % 2 == 0) and ((lane_idx // 4) % 4 == 0)

            for nt in range(local_n_tiles):
                n_tile = n_start + nt
                k_pipe.consumer_wait(k_cons)
                stage_idx = k_cons.index
                acc.fill(0.0)
                cute.copy(s2r_k, tCsK_v[None, None, 0, stage_idx], tCrK_v[None, None, 0])
                for kb in cutlass.range_constexpr(num_k):
                    cur = kb % 2
                    nxt = (kb + 1) % 2
                    if cutlass.const_expr(kb + 1 < num_k):
                        cute.copy(s2r_k, tCsK_v[None, None, kb + 1, stage_idx], tCrK_v[None, None, nxt])
                    cute.gemm(tiled_mma, acc, tCrQ[None, None, kb], tCrK[None, None, cur], acc)
                # Order generic-proxy ldmatrix reads before async-proxy TMA overwrites this K stage.
                cute.arch.fence_view_async_shared()
                k_pipe.consumer_release(k_cons)
                k_cons.advance()

                n_base = n_tile * self.bn
                interior = (m_base + self.bm <= m_valid) and (n_base + self.bn <= n_valid)
                if interior:
                    for mi in cutlass.range_constexpr(num_m):
                        for ni in cutlass.range_constexpr(num_n):
                            for half in cutlass.range_constexpr(2):
                                v0_idx = half * 2
                                v1_idx = half * 2 + 1
                                r_loc, c0_loc = c_id[v0_idx, mi, ni]
                                a0 = acc[v0_idx, mi, ni]
                                a1 = acc[v1_idx, mi, ni]
                                m = cute.arch.fmax(a0, a1)
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=1))
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=4))
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=8))
                                s = cute.math.exp2(a0 - m, approx=True, ftz=True) + cute.math.exp2(a1 - m, approx=True, ftz=True)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=1)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=4)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=8)
                                if is_writer:
                                    lse = m + cute.math.log2(s, approx=True, ftz=True)
                                    mO[(m_base + r_loc) // 4, (n_base + c0_loc) // 4, head_l] = (lse * ln2).to(self.out_dtype)
                else:
                    for mi in cutlass.range_constexpr(num_m):
                        for ni in cutlass.range_constexpr(num_n):
                            for half in cutlass.range_constexpr(2):
                                v0_idx = half * 2
                                v1_idx = half * 2 + 1
                                r_loc, c0_loc = c_id[v0_idx, mi, ni]
                                _, c1_loc = c_id[v1_idx, mi, ni]
                                g_r = m_base + r_loc
                                g_c0 = n_base + c0_loc
                                g_c1 = n_base + c1_loc
                                a0 = acc[v0_idx, mi, ni]
                                a1 = acc[v1_idx, mi, ni]
                                if g_r >= m_valid or g_c0 >= n_valid:
                                    a0 = neg
                                if g_r >= m_valid or g_c1 >= n_valid:
                                    a1 = neg
                                m = cute.arch.fmax(a0, a1)
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=1))
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=4))
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=8))
                                s = cute.math.exp2(a0 - m, approx=True, ftz=True) + cute.math.exp2(a1 - m, approx=True, ftz=True)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=1)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=4)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=8)
                                if is_writer:
                                    lse = neg
                                    if m > half_neg:
                                        lse = m + cute.math.log2(s, approx=True, ftz=True)
                                    q_blk = g_r // 4
                                    k_blk = g_c0 // 4
                                    if q_blk < mout and k_blk < nout:
                                        mO[q_blk, k_blk, head_l] = (lse * ln2).to(self.out_dtype)


class CuteScoreTopkKernel:
    """Fused Q-resident BF16 score + FP32 SMEM row cache + warp-register secant top-k."""

    def __init__(self, max_g: int, iters: int = 16, bm: int = 32, bn: int = 32):
        self.bm = bm
        self.bn = bn
        self.d = 128
        self.k_stages = 2
        self.warps_m = 2
        self.warps_n = 2
        self.mma_warps = 4
        self.threads = 160
        self.rows_per_cta = bm // 4
        self.g_stride = ((max_g + 15) // 16) * 16
        self.elems_per_lane = (max_g + 31) // 32
        self.iters = iters
        self.dtype = cutlass.BFloat16
        self.score_dtype = cutlass.Float32
        self.acc_dtype = cutlass.Float32

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mIdx: cute.Tensor,
        m_valid: cutlass.Int32,
        n_valid: cutlass.Int32,
        g_cols: cutlass.Int32,
        topk: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        op = warp.MmaF16BF16Op(self.dtype, self.acc_dtype, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(
            op,
            cute.make_layout((self.warps_m, self.warps_n, 1)),
            permutation_mnk=(self.warps_m * 16, self.warps_n * 16, 16),
        )
        q_layout = utils.LayoutEnum.from_tensor(mQ)
        k_layout = utils.LayoutEnum.from_tensor(mK)
        q_smem_layout = sm90_utils.make_smem_layout_a(
            q_layout, (self.bm, self.bn, self.d), self.dtype, 1
        )
        k_smem_layout = sm90_utils.make_smem_layout_b(
            k_layout, (self.bm, self.bn, self.d), self.dtype, self.k_stages
        )
        q_smem_1 = cute.slice_(q_smem_layout, (None, None, 0))
        k_smem_1 = cute.slice_(k_smem_layout, (None, None, 0))
        tma_op = cpasync.CopyBulkTensorTileG2SOp()
        tma_atom_q, tma_tensor_q = cpasync.make_tiled_tma_atom(
            tma_op, mQ, q_smem_1, (self.bm, self.d)
        )
        tma_atom_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            tma_op, mK, k_smem_1, (self.bn, self.d)
        )
        smem_elems = max(cute.cosize(q_smem_layout), cute.cosize(k_smem_layout))
        score_elems = self.rows_per_cta * self.g_stride

        @cute.struct
        class SharedStorage:
            q_mbar: cute.struct.MemRange[cutlass.Int64, 2]
            k_mbar: cute.struct.MemRange[cutlass.Int64, self.k_stages * 2]
            buf: cute.struct.Align[cute.struct.MemRange[self.dtype, smem_elems], 1024]
            sScore: cute.struct.Align[
                cute.struct.MemRange[self.score_dtype, score_elems], 128
            ]

        self.shared_storage = SharedStorage
        grid_m = (mQ.shape[0] + self.bm - 1) // self.bm
        grid_l = mQ.shape[2]
        n_tiles = (mK.shape[0] + self.bn - 1) // self.bn
        self.kernel(
            tma_atom_q, tma_tensor_q, tma_atom_k, tma_tensor_k, mIdx,
            q_smem_layout, k_smem_layout, tiled_mma,
            m_valid, n_valid, g_cols, topk, n_tiles,
        ).launch(
            grid=(grid_m, grid_l, 1),
            block=(self.threads, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mK: cute.Tensor,
        mIdx: cute.Tensor,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        m_valid: cutlass.Int32,
        n_valid: cutlass.Int32,
        g_cols: cutlass.Int32,
        topk: cutlass.Int32,
        n_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, head_l, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % 32

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sQ = storage.buf.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        sK = storage.buf.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        sScore = storage.sScore.get_tensor(
            cute.make_layout((self.rows_per_cta, self.g_stride), stride=(self.g_stride, 1))
        )
        q_bytes = cute.size_in_bytes(self.dtype, cute.slice_(q_smem_layout, (None, None, 0)))
        k_bytes = cute.size_in_bytes(self.dtype, cute.slice_(k_smem_layout, (None, None, 0)))
        cta_layout_vmnk = cute.make_layout((1, 1, 1, 1))
        q_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mma_warps),
            tx_count=q_bytes,
            barrier_storage=storage.q_mbar.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
        )
        k_pipe = pipeline.PipelineTmaAsync.create(
            num_stages=self.k_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.mma_warps),
            tx_count=k_bytes,
            barrier_storage=storage.k_mbar.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
        )
        gQ = cute.local_tile(mQ, (self.bm, self.d), (None, None, None))[(None, None, m_tile, None, head_l)]
        gK = cute.local_tile(mK, (self.bn, self.d), (None, None, None))[(None, None, None, 0, head_l)]
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_atom_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2), cute.group_modes(gQ, 0, 2)
        )
        tKsK, tKgK = cpasync.tma_partition(
            tma_atom_k, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gK, 0, 2)
        )
        mout = mIdx.shape[0]
        m_base = m_tile * self.bm

        if warp_idx == self.mma_warps:
            if lane_idx == 0:
                q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)
                q_pipe.producer_acquire(q_prod)
                cute.copy(tma_atom_q, tQgQ[(None, 0)], tQsQ[(None, 0)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))
                q_prod.advance()
                q_pipe.producer_tail(q_prod)
                k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.k_stages)
                for nt in range(n_tiles):
                    k_pipe.producer_acquire(k_prod)
                    cute.copy(
                        tma_atom_k, tKgK[(None, nt)], tKsK[(None, k_prod.index)],
                        tma_bar_ptr=k_pipe.producer_get_barrier(k_prod),
                    )
                    k_prod.advance()
                k_pipe.producer_tail(k_prod)
        else:
            q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            k_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.k_stages)
            thr_mma = tiled_mma.get_slice(tidx)
            tCsQ = thr_mma.partition_A(sQ)
            tCsK = thr_mma.partition_B(sK)
            tCrQ = tiled_mma.make_fragment_A(tCsQ[None, None, None, 0])
            tCrK = tiled_mma.make_fragment_B(tCsK[None, None, None, 0])
            acc_shape = thr_mma.partition_C(cute.make_identity_tensor((self.bm, self.bn))).shape[:3]
            acc = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
            atom_ld = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(False, 4), self.dtype)
            s2r_q = cute.make_tiled_copy_A(atom_ld, tiled_mma)
            s2r_k = cute.make_tiled_copy_B(atom_ld, tiled_mma)
            thr_ld_q = s2r_q.get_slice(tidx)
            thr_ld_k = s2r_k.get_slice(tidx)
            tCsQ_v = thr_ld_q.partition_S(sQ)
            tCrQ_v = thr_ld_q.retile(tCrQ)
            tCsK_v = thr_ld_k.partition_S(sK)
            tCrK_v = thr_ld_k.retile(tCrK)

            q_pipe.consumer_wait(q_cons)
            num_k = cute.size(tCrQ, mode=[2])
            for kb in cutlass.range_constexpr(num_k):
                cute.copy(s2r_q, tCsQ_v[None, None, kb, 0], tCrQ_v[None, None, kb])
            # Order generic-proxy ldmatrix reads before async-proxy TMA reuses shared memory.
            cute.arch.fence_view_async_shared()
            q_pipe.consumer_release(q_cons)

            c_id = thr_mma.partition_C(cute.make_identity_tensor((self.bm, self.bn)))
            num_m = cute.size(acc, mode=[1])
            num_n = cute.size(acc, mode=[2])
            neg = cutlass.Float32(_NEG)
            half_neg = cutlass.Float32(_NEG * 0.5)
            ln2 = cutlass.Float32(_LN2)
            is_writer = (lane_idx % 2 == 0) and ((lane_idx // 4) % 4 == 0)

            for n_tile in range(n_tiles):
                k_pipe.consumer_wait(k_cons)
                stage_idx = k_cons.index
                acc.fill(0.0)
                cute.copy(s2r_k, tCsK_v[None, None, 0, stage_idx], tCrK_v[None, None, 0])
                for kb in cutlass.range_constexpr(num_k):
                    cur = kb % 2
                    nxt = (kb + 1) % 2
                    if cutlass.const_expr(kb + 1 < num_k):
                        cute.copy(s2r_k, tCsK_v[None, None, kb + 1, stage_idx], tCrK_v[None, None, nxt])
                    cute.gemm(tiled_mma, acc, tCrQ[None, None, kb], tCrK[None, None, cur], acc)
                # Order generic-proxy ldmatrix reads before async-proxy TMA overwrites this K stage.
                cute.arch.fence_view_async_shared()
                k_pipe.consumer_release(k_cons)
                k_cons.advance()

                n_base = n_tile * self.bn
                interior = (m_base + self.bm <= m_valid) and (n_base + self.bn <= n_valid)
                if interior:
                    for mi in cutlass.range_constexpr(num_m):
                        for ni in cutlass.range_constexpr(num_n):
                            for half in cutlass.range_constexpr(2):
                                v0_idx = half * 2
                                v1_idx = half * 2 + 1
                                r_loc, c0_loc = c_id[v0_idx, mi, ni]
                                a0 = acc[v0_idx, mi, ni]
                                a1 = acc[v1_idx, mi, ni]
                                m = cute.arch.fmax(a0, a1)
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=1))
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=4))
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=8))
                                s = cute.math.exp2(a0 - m, approx=True, ftz=True) + cute.math.exp2(a1 - m, approx=True, ftz=True)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=1)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=4)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=8)
                                if is_writer:
                                    lse = m + cute.math.log2(s, approx=True, ftz=True)
                                    sScore[r_loc // 4, (n_base + c0_loc) // 4] = (lse * ln2).to(self.score_dtype)
                else:
                    for mi in cutlass.range_constexpr(num_m):
                        for ni in cutlass.range_constexpr(num_n):
                            for half in cutlass.range_constexpr(2):
                                v0_idx = half * 2
                                v1_idx = half * 2 + 1
                                r_loc, c0_loc = c_id[v0_idx, mi, ni]
                                _, c1_loc = c_id[v1_idx, mi, ni]
                                g_r = m_base + r_loc
                                g_c0 = n_base + c0_loc
                                g_c1 = n_base + c1_loc
                                a0 = acc[v0_idx, mi, ni]
                                a1 = acc[v1_idx, mi, ni]
                                if g_r >= m_valid or g_c0 >= n_valid:
                                    a0 = neg
                                if g_r >= m_valid or g_c1 >= n_valid:
                                    a1 = neg
                                m = cute.arch.fmax(a0, a1)
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=1))
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=4))
                                m = cute.arch.fmax(m, cute.arch.shuffle_sync_bfly(m, offset=8))
                                s = cute.math.exp2(a0 - m, approx=True, ftz=True) + cute.math.exp2(a1 - m, approx=True, ftz=True)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=1)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=4)
                                s = s + cute.arch.shuffle_sync_bfly(s, offset=8)
                                if is_writer:
                                    lse = neg
                                    if m > half_neg:
                                        lse = m + cute.math.log2(s, approx=True, ftz=True)
                                    k_blk = g_c0 // 4
                                    if k_blk < g_cols:
                                        sScore[r_loc // 4, k_blk] = (lse * ln2).to(self.score_dtype)

            cute.arch.barrier(barrier_id=2, number_of_threads=self.mma_warps * 32)

            vals = cute.make_rmem_tensor((self.elems_per_lane,), cutlass.Float32)
            neg_inf = cutlass.Float32(-1e38)
            pos_inf = cutlass.Float32(1e38)
            f_topk = cutlass.Float32(topk)
            f_g = cutlass.Float32(g_cols)
            rows_per_warp = self.rows_per_cta // self.mma_warps

            for r_sub in cutlass.range_constexpr(rows_per_warp):
                row_idx = warp_idx * rows_per_warp + r_sub
                global_q = (m_base // 4) + row_idx
                if global_q < mout:
                    lo_l = pos_inf
                    hi_l = neg_inf
                    for j in cutlass.range_constexpr(self.elems_per_lane):
                        col = lane_idx + 32 * j
                        v = neg_inf
                        if col < g_cols:
                            v = sScore[row_idx, col]
                            lo_l = cute.arch.fmin(lo_l, v)
                            hi_l = cute.arch.fmax(hi_l, v)
                        vals[j] = v
                    for s in cutlass.range_constexpr(5):
                        off = 16 >> s
                        lo_l = cute.arch.fmin(lo_l, cute.arch.shuffle_sync_bfly(lo_l, offset=off))
                        hi_l = cute.arch.fmax(hi_l, cute.arch.shuffle_sync_bfly(hi_l, offset=off))
                    lo = lo_l
                    hi = hi_l + cutlass.Float32(1.0)
                    clo = f_g
                    chi = cutlass.Float32(0.0)
                    for _ in range(self.iters):
                        den = clo - chi
                        denom = den if den > cutlass.Float32(0.5) else cutlass.Float32(1.0)
                        t = (clo - f_topk) / denom
                        t = cute.arch.fmax(cutlass.Float32(0.05), cute.arch.fmin(cutlass.Float32(0.95), t))
                        mid = lo + (hi - lo) * t
                        cnt_i = cutlass.Int32(0)
                        for j in cutlass.range_constexpr(self.elems_per_lane):
                            col = lane_idx + 32 * j
                            if col < g_cols and vals[j] >= mid:
                                cnt_i = cnt_i + cutlass.Int32(1)
                        for s in cutlass.range_constexpr(5):
                            off = 16 >> s
                            cnt_i = cnt_i + cute.arch.shuffle_sync_bfly(cnt_i, offset=off)
                        if cnt_i >= topk:
                            lo = mid
                            clo = cutlass.Float32(cnt_i)
                        else:
                            hi = mid
                            chi = cutlass.Float32(cnt_i)
                    my_cnt = cutlass.Int32(0)
                    for j in cutlass.range_constexpr(self.elems_per_lane):
                        col = lane_idx + 32 * j
                        if col < g_cols and vals[j] >= lo:
                            my_cnt = my_cnt + cutlass.Int32(1)
                    prefix = my_cnt
                    for s in cutlass.range_constexpr(5):
                        off = 1 << s
                        up = cute.arch.shuffle_sync_up(prefix, offset=off)
                        if lane_idx >= off:
                            prefix = prefix + up
                    base = prefix - my_cnt
                    for j in cutlass.range_constexpr(self.elems_per_lane):
                        col = lane_idx + 32 * j
                        if col < g_cols and vals[j] >= lo:
                            if base < topk:
                                mIdx[global_q, base, head_l] = col
                            base = base + cutlass.Int32(1)


class CuteTopkKernel:
    """Standalone warp-per-row secant top-k kernel (0 SMEM, 0 CTA barriers).

    Each warp owns one row of ``mScores[rows, G]``: loads the row via 128-bit
    coalesced vector loads into registers, runs ``iters`` secant threshold steps
    via warp butterfly reductions, and writes matching indices coalesced with
    ``vote_ballot_sync`` + ``popc``.
    """

    def __init__(
        self,
        max_g: int,
        elem_bytes: int = 4,
        iters: int = 16,
        warps_per_cta: int = 2,
    ):
        self.warps_per_cta = warps_per_cta
        self.threads = warps_per_cta * 32
        self.vec = 16 // elem_bytes
        max_quads = (max_g + 2 * self.vec - 2) // self.vec
        self.vec_iters = (max_quads + 31) // 32
        self.elems_per_lane = self.vec_iters * self.vec
        self.iters = iters

    @cute.jit
    def __call__(
        self,
        mFlat: cute.Tensor,  # (rows * G,), 16B-aligned base pointer
        mOut: cute.Tensor,  # (rows, topk) int32
        rows: cutlass.Int32,
        g_cols: cutlass.Int32,
        topk: cutlass.Int32,
        n_vecs: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        mFlatVec = cute.make_tensor(
            mFlat.iterator,
            cute.make_layout((n_vecs, self.vec), stride=(self.vec, 1)),
        )
        grid_x = (rows + self.warps_per_cta - 1) // self.warps_per_cta
        self.kernel(mFlatVec, mFlat, mOut, rows, g_cols, topk, n_vecs).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mFlatVec: cute.Tensor,
        mFlat: cute.Tensor,
        mOut: cute.Tensor,
        rows: cutlass.Int32,
        g_cols: cutlass.Int32,
        topk: cutlass.Int32,
        n_vecs: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % 32
        row = bidx * self.warps_per_cta + warp_idx
        if row < rows:
            vals = cute.make_rmem_tensor((self.elems_per_lane,), cutlass.Float32)
            neg_inf = cutlass.Float32(-1e38)
            pos_inf = cutlass.Float32(1e38)

            row_start = cutlass.Int64(row) * cutlass.Int64(g_cols)
            row_end = row_start + cutlass.Int64(g_cols)
            q_start = row_start // cutlass.Int64(self.vec)
            head_off = cutlass.Int32(row_start - q_start * cutlass.Int64(self.vec))
            u_g = cutlass.Uint32(g_cols)

            for j in cutlass.range_constexpr(self.vec_iters):
                q_idx = q_start + cutlass.Int64(lane_idx + 32 * j)
                q_base = q_idx * cutlass.Int64(self.vec)
                if q_base < row_end:
                    if q_idx < n_vecs:
                        v_raw = mFlatVec[q_idx, None].load()
                        for c in cutlass.range_constexpr(self.vec):
                            vals[j * self.vec + c] = v_raw[c].to(cutlass.Float32)
                    else:
                        for c in cutlass.range_constexpr(self.vec):
                            e_idx = q_base + cutlass.Int64(c)
                            if e_idx < row_end:
                                vals[j * self.vec + c] = mFlat[e_idx].to(cutlass.Float32)
                            else:
                                vals[j * self.vec + c] = neg_inf
                else:
                    for c in cutlass.range_constexpr(self.vec):
                        vals[j * self.vec + c] = neg_inf

            lo_l = pos_inf
            hi_l = neg_inf
            for j in cutlass.range_constexpr(self.vec_iters):
                base_col = (lane_idx + 32 * j) * self.vec - head_off
                for c in cutlass.range_constexpr(self.vec):
                    col = base_col + c
                    idx = j * self.vec + c
                    if cutlass.Uint32(col) < u_g:
                        v = vals[idx]
                        lo_l = cute.arch.fmin(lo_l, v)
                        hi_l = cute.arch.fmax(hi_l, v)
                    else:
                        vals[idx] = neg_inf

            for s in cutlass.range_constexpr(5):
                off = 16 >> s
                lo_l = cute.arch.fmin(lo_l, cute.arch.shuffle_sync_bfly(lo_l, offset=off))
                hi_l = cute.arch.fmax(hi_l, cute.arch.shuffle_sync_bfly(hi_l, offset=off))

            lo = lo_l
            hi = hi_l + cutlass.Float32(1.0)
            clo = cutlass.Float32(g_cols)
            chi = cutlass.Float32(0.0)
            f_topk = cutlass.Float32(topk)

            for _ in range(self.iters):
                den = clo - chi
                denom = den if den > cutlass.Float32(0.5) else cutlass.Float32(1.0)
                t = (clo - f_topk) / denom
                t = cute.arch.fmax(
                    cutlass.Float32(0.05), cute.arch.fmin(cutlass.Float32(0.95), t)
                )
                mid = lo + (hi - lo) * t
                cnt_i = cutlass.Int32(0)
                for j in cutlass.range_constexpr(self.vec_iters):
                    base_col = (lane_idx + 32 * j) * self.vec - head_off
                    for c in cutlass.range_constexpr(self.vec):
                        col = base_col + c
                        if cutlass.Uint32(col) < u_g and vals[j * self.vec + c] >= mid:
                            cnt_i = cnt_i + cutlass.Int32(1)
                for s in cutlass.range_constexpr(5):
                    off = 16 >> s
                    cnt_i = cnt_i + cute.arch.shuffle_sync_bfly(cnt_i, offset=off)
                if cnt_i >= topk:
                    lo = mid
                    clo = cutlass.Float32(cnt_i)
                else:
                    hi = mid
                    chi = cutlass.Float32(cnt_i)

            written = cutlass.Int32(0)
            lane_mask_lt = (cutlass.Uint32(1) << cutlass.Uint32(lane_idx)) - cutlass.Uint32(1)
            for j in cutlass.range_constexpr(self.vec_iters):
                if written < topk:
                    base_col = (lane_idx + 32 * j) * self.vec - head_off
                    for c in cutlass.range_constexpr(self.vec):
                        col = base_col + c
                        sel = (cutlass.Uint32(col) < u_g) and (vals[j * self.vec + c] >= lo)
                        mask = cutlass.Uint32(cute.arch.vote_ballot_sync(sel))
                        rank = cutlass.Int32(cute.arch.popc(mask & lane_mask_lt))
                        pos = written + rank
                        if sel and (pos < topk):
                            mOut[row, pos] = col
                        written = written + cutlass.Int32(cute.arch.popc(mask))
