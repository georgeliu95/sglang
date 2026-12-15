# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the built-in GB10 BF16 head-group RDMA overlap pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
    gb10_head_pipeline as ghp,
    prepared_sage_attention as psa,
)


@dataclass
class _FakeV2GStats:
    """Matches FlashInfer V2GStats: four tensor fields plus four required metadata fields."""

    k_mean_global: torch.Tensor
    v_scale_global: torch.Tensor
    q_amax_final: torch.Tensor
    k_amax_final: torch.Tensor
    stats_protocol: str
    rank: int
    world_size: int
    used_sequence: int


def test_band_stats_preserves_metadata_fields_and_head_interleaving():
    world, local_heads = 8, 7
    heads = world * local_heads
    vals = torch.arange(heads, dtype=torch.float32).view(1, heads, 1)
    stats = _FakeV2GStats(
        k_mean_global=vals.clone(),
        v_scale_global=vals.clone(),
        q_amax_final=vals.clone(),
        k_amax_final=vals.clone(),
        stats_protocol="v2g",
        rank=3,
        world_size=world,
        used_sequence=37820,
    )
    bands = ghp.band_stats(stats, local_heads=local_heads, world=world)
    assert len(bands) == local_heads
    for g, band in enumerate(bands):
        assert band.stats_protocol == "v2g"
        assert band.rank == 3
        assert band.world_size == world
        assert band.used_sequence == 37820
        expected = [r * local_heads + g for r in range(world)]
        assert band.k_mean_global[0, :, 0].tolist() == expected


def test_deps_mode_falls_back_to_events_under_low_hw_connections(monkeypatch):
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    assert ghp._deps_mode() == "flags"
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "5")
    assert ghp._deps_mode() == "events"
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "6")
    assert ghp._deps_mode() == "flags"
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    assert ghp._deps_mode() == "flags"


def test_band_order_and_slot_specs_geometry():
    order = ghp.band_order(local_heads=7, world=8)
    assert len(order) == 56
    assert sorted(order) == list(range(56))
    # Band 0 holds each rank's head 0: [0, 7, 14, 21, 28, 35, 42, 49]
    assert order[:8] == [0, 7, 14, 21, 28, 35, 42, 49]

    specs = ghp.slot_specs(8, (4736, 56, 128))
    assert len(specs) == 15  # 7 input + 7 output + 1 stats
    assert all(op == "all_to_all" for _, op in specs[:14])
    assert specs[14] == (56 * (6 * 128 + 2) * 4, "all_gather")
    assert all(n % 128 == 0 for n, _ in specs[:7])
    assert all(n == 4736 * 128 * 2 for n, _ in specs[7:14])


def test_slot_specs_rejects_invalid_geometry():
    with pytest.raises(ValueError):
        ghp.slot_specs(3, (64, 12, 128))
    with pytest.raises(ValueError):
        ghp.slot_specs(8, (64, 56, 64))
    with pytest.raises(ValueError):
        ghp.slot_specs(8, (64, 50, 128))


def test_try_head_pipeline_forward_rejects_cpu_or_disabled_nccl_free(monkeypatch):
    q = torch.empty((64, 56, 128), dtype=torch.bfloat16)
    impl = SimpleNamespace(
        softmax_scale=0.1,
        layer_enabled=True,
        schedule=SimpleNamespace(n_q=4, n_k=4, sparsity=0.75, min_seq_len=4096),
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.distributed.spark_collectives.nccl_free",
        lambda: True,
    )
    assert (
        psa._try_head_pipeline_forward(
            q,
            q,
            q,
            group=None,
            used=512,
            world=8,
            impl=impl,
            query_block_mask=None,
            run_dense=True,
            transport=None,
        )
        is None
    )


@pytest.mark.parametrize("run_dense", [True, False])
def test_try_head_pipeline_forward_dispatches_bf16_lossless(monkeypatch, run_dense):
    captured = {}

    class _FakeCudaTensor:
        is_cuda = True
        dtype = torch.bfloat16
        ndim = 3
        shape = (4736, 56, 128)

    fake = _FakeCudaTensor()
    mask = torch.ones((591,), dtype=torch.bool)
    sentinel = object()

    def _fake_forward(q, k, v, **kwargs):
        captured["kwargs"] = kwargs
        return sentinel

    impl = SimpleNamespace(
        softmax_scale=128**-0.5,
        layer_enabled=True,
        schedule=SimpleNamespace(n_q=4, n_k=4, sparsity=0.75, min_seq_len=4096),
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.distributed.spark_collectives.nccl_free",
        lambda: True,
    )
    monkeypatch.setattr(psa, "_load_head_pipeline_forward", lambda: _fake_forward)
    monkeypatch.setattr(psa, "_group_supports_head_pipeline", lambda group: True)

    res = psa._try_head_pipeline_forward(
        fake,
        fake,
        fake,
        group="fake-group",
        used=37820,
        world=8,
        impl=impl,
        query_block_mask=mask,
        run_dense=run_dense,
        transport=None,
    )
    assert res is sentinel
    assert captured["kwargs"]["routed"] is (not run_dense)
    assert captured["kwargs"]["mask"] is (None if run_dense else mask)
    assert captured["kwargs"]["used"] == 37820
    assert captured["kwargs"]["schedule"] is impl.schedule
    assert captured["kwargs"]["qknorm_rope"] is None


def test_prepared_subblock_sage_declines_without_fallback_when_qknorm_rope_unhandled(
    monkeypatch,
):
    """If qknorm_rope is fused-in, declining head pipeline must return None rather than
    sending raw un-normed Q/K into dense Sage or FlashInfer ulysses fallback."""
    q = torch.empty((64, 56, 128), dtype=torch.bfloat16)
    spec = ghp.QKNormRopeSpec(
        q_weight=torch.ones(128, dtype=torch.bfloat16),
        k_weight=torch.ones(128, dtype=torch.bfloat16),
        cos_sin_cache=torch.ones((64, 96), dtype=torch.bfloat16),
        positions=torch.arange(64, dtype=torch.int64),
        eps=1e-6,
    )
    impl = SimpleNamespace(
        softmax_scale=128**-0.5,
        layer_enabled=True,
        _step_enabled=lambda: False,
        dense_impl=SimpleNamespace(quantize_before_a2a=True),
        schedule=SimpleNamespace(
            quantize_before_a2a=True, n_q=4, n_k=4, sparsity=0.75, min_seq_len=4096
        ),
    )
    dense_called = False

    def _forbid_dense(*args, **kwargs):
        nonlocal dense_called
        dense_called = True
        raise AssertionError("dense Sage must not receive raw un-normed Q/K")

    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.layers.attention.backends.prepared_sage_attn._load_prepared_dense_sage_kernel",
        lambda: (_ for _ in ()).throw(ImportError("no sageattention")),
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.layers.attention.backends.prepared_sage_attn.prepared_dense_sage_attention_forward",
        _forbid_dense,
        raising=False,
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.distributed.sage_ulysses_route.resolve_prepared_sage_route",
        lambda *a, **kw: (SimpleNamespace(enabled=True, reason="ok"), "fake-group"),
    )
    monkeypatch.setattr(psa, "_try_head_pipeline_forward", lambda *a, **kw: None)

    out = psa.prepared_subblock_sage_attention_forward(
        q,
        q,
        q,
        impl=impl,
        cu_seqlens_host=(0, 512, 512),
        max_seqlen=512,
        ulysses_active=True,
        ring_active=False,
        qknorm_rope=spec,
    )
    assert out is None
    assert not dense_called


def test_prepared_subblock_sage_declines_dense_qknorm_fusion_when_sageattention_installed(
    monkeypatch,
):
    """When prepared dense SageAttention is installed, dense steps with qknorm_rope
    must decline so every rank selects the same prepared dense collective."""
    q = torch.empty((64, 56, 128), dtype=torch.bfloat16)
    spec = ghp.QKNormRopeSpec(
        q_weight=torch.ones(128, dtype=torch.bfloat16),
        k_weight=torch.ones(128, dtype=torch.bfloat16),
        cos_sin_cache=torch.ones((64, 96), dtype=torch.bfloat16),
        positions=torch.arange(64, dtype=torch.int64),
        eps=1e-6,
    )
    impl = SimpleNamespace(
        softmax_scale=128**-0.5,
        layer_enabled=True,
        _step_enabled=lambda: False,
        dense_impl=SimpleNamespace(quantize_before_a2a=True),
        schedule=SimpleNamespace(
            quantize_before_a2a=True, n_q=4, n_k=4, sparsity=0.75, min_seq_len=4096
        ),
    )
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.layers.attention.backends.prepared_sage_attn._load_prepared_dense_sage_kernel",
        lambda: object(),
    )
    head_pipeline_called = False

    def _forbid_head_pipeline(*args, **kwargs):
        nonlocal head_pipeline_called
        head_pipeline_called = True
        raise AssertionError("head pipeline must not run when dense Sage is installed")

    monkeypatch.setattr(psa, "_try_head_pipeline_forward", _forbid_head_pipeline)
    out = psa.prepared_subblock_sage_attention_forward(
        q,
        q,
        q,
        impl=impl,
        cu_seqlens_host=(0, 512, 512),
        max_seqlen=512,
        ulysses_active=True,
        ring_active=False,
        qknorm_rope=spec,
    )
    assert out is None
    assert not head_pipeline_called


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_qknorm_rope_sage_pack_matches_unfused_flashinfer_bit_exact():
    """Simulate all 8 shards of MiniMax-H3 (shard=4728, H=56, W=8, used=37820) on one GPU
    and assert byte-exact parity against fused_inplace_qknorm_rope + FlashInfer ulysses_lowp."""
    flashinfer_lowp = pytest.importorskip("flashinfer.comm._ulysses_lowp")
    from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import (
        fused_inplace_qknorm_rope,
    )
    from sglang.kernels.ops.diffusion.rope.qknorm_rope_sage_pack_jit import (
        can_use_qknorm_rope_sage_pack,
        chunk_count,
        qknorm_rope_sage_pack_module,
    )

    cap = flashinfer_lowp.capability()
    if not cap["supported"] or cap.get("layout_class") != "UlyssesLowpSageLayout":
        pytest.skip("FlashInfer SM89/SM120 ulysses_lowp layout unsupported on this device")

    shard, heads, world, used, eps = 4728, 56, 8, 37820, 1e-6
    local_heads = heads // world
    chunk_bytes = ghp.band_chunk_bytes(shard, 1, 128)
    per_rank = heads * (6 * 128 + 2)
    mod = qknorm_rope_sage_pack_module()

    g = torch.Generator(device="cuda").manual_seed(1101)
    qw = torch.randn((128,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5 + 1.0
    kw = torch.randn((128,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5 + 1.0
    angles = torch.randn((shard, 48), device="cuda", dtype=torch.float32, generator=g)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16).contiguous()
    positions = torch.arange(shard, device="cuda", dtype=torch.int64)
    raw = [
        torch.randn((shard, 3 * heads * 128), device="cuda", dtype=torch.bfloat16, generator=g)
        for _ in range(world)
    ]

    def _split(buf):
        q, k, v = buf.split(heads * 128, dim=-1)
        return q.view(shard, heads, 128), k.view(shard, heads, 128), v.view(shard, heads, 128)

    ref_bufs = [x.clone() for x in raw]
    ref_sends, ref_ctxs = [], []
    for r in range(world):
        q, k, v = _split(ref_bufs[r])
        fused_inplace_qknorm_rope(
            q, k, qw, kw, cos_sin, positions,
            is_neox=True, eps=eps, head_dim=128, rope_dim=96, round_norm_before_rope=True,
        )
        local_used = max(0, min(shard, used - r * shard))
        if local_used < shard:
            q[local_used:].zero_()
            k[local_used:].zero_()
            v[local_used:].zero_()
        send, ctx = flashinfer_lowp.local_stats(
            q[None], k[None], v[None], rank=r, world_size=world, used_sequence=used
        )
        ref_sends.append(send)
        ref_ctxs.append(ctx)
    ref_gathered = torch.stack(ref_sends, dim=0).contiguous()

    fus_bufs = [x.clone() for x in raw]
    fus_sends, fus_bands, fus_ptrs = [], [], []
    for r in range(world):
        q, k, v = _split(fus_bufs[r])
        assert can_use_qknorm_rope_sage_pack(q, k, v, qw, kw, cos_sin, positions)
        bands = [
            torch.zeros((world, chunk_bytes), dtype=torch.uint8, device="cuda")
            for _ in range(local_heads)
        ]
        ptrs = torch.tensor([b.data_ptr() for b in bands], dtype=torch.int64, device="cuda")
        kp = torch.empty((heads, chunk_count(shard), 128), dtype=torch.float32, device="cuda")
        vp = torch.empty_like(kp)
        send = torch.empty((per_rank,), dtype=torch.float32, device="cuda")
        mod.kv_stats_and_q_boundary(
            q, k, v, qw, kw, cos_sin, positions, ptrs, kp, vp, send, r, world, used, eps
        )
        mod.q_interior_pack(q, qw, cos_sin, positions, ptrs, r, world, used, eps)
        fus_sends.append(send)
        fus_bands.append(bands)
        fus_ptrs.append(ptrs)
    fus_gathered = torch.stack(fus_sends, dim=0).contiguous()

    order = torch.tensor(ghp.band_order(local_heads, world), device="cuda")
    for r in range(world):
        rq, rk, rv = _split(ref_bufs[r])
        fq, fk, fv = _split(fus_bufs[r])
        assert torch.equal(rk, fk)
        assert torch.equal(ref_sends[r], fus_sends[r])
        ref_stats = flashinfer_lowp.finalize_stats(ref_gathered, ref_ctxs[r], rk[None])
        per_band = ghp.band_stats(ref_stats, local_heads, world, order)
        km = torch.empty((1, heads, 128), dtype=torch.bfloat16, device="cuda")
        vs = torch.empty((1, heads, 128), dtype=torch.float32, device="cuda")
        qbf = torch.empty((heads, 2), dtype=torch.float32, device="cuda")
        kbf = torch.empty((heads, 2), dtype=torch.float32, device="cuda")
        mod.finalize_and_pack_q_boundary(
            fus_gathered, fq, fus_ptrs[r], km, vs, qbf, kbf, r, world, used
        )
        assert torch.equal(ref_stats.k_mean_global, km)
        assert torch.equal(ref_stats.v_scale_global, vs)
        for band_idx in range(local_heads):
            sl = slice(band_idx, None, local_heads)
            ref_band = torch.zeros((world, chunk_bytes), dtype=torch.uint8, device="cuda")
            flashinfer_lowp.quant_and_pack(
                rq[None, :, sl], rk[None, :, sl], rv[None, :, sl], per_band[band_idx], out=ref_band
            )
            mod.quant_kv_fused_band(
                fk, fv, km, kbf, vs, fus_bands[r][band_idx], band_idx, r, world, used
            )
            assert torch.equal(ref_band, fus_bands[r][band_idx])

    # Cancellation-sensitive 8-rank sum check matching ATen's stride-4 unrolled sum(dim=0).
    cancel_g = torch.zeros((world, per_rank), device="cuda", dtype=torch.float32)
    cancel_vals = [4096.0, 2.0**-12, 0.0, 0.0, -4096.0, 0.0, 0.0, 0.0]
    for r, val in enumerate(cancel_vals):
        cancel_g[r, : heads * 128] = val
    ref_cancel_mean = (
        (cancel_g[:, : heads * 128].sum(dim=0).view(1, heads, 128) / used)
        .to(torch.bfloat16)
        .contiguous()
    )
    fq0, _, _ = _split(fus_bufs[0])
    km_c = torch.empty((1, heads, 128), dtype=torch.bfloat16, device="cuda")
    vs_c = torch.empty((1, heads, 128), dtype=torch.float32, device="cuda")
    qbf_c = torch.empty((heads, 2), dtype=torch.float32, device="cuda")
    kbf_c = torch.empty((heads, 2), dtype=torch.float32, device="cuda")
    mod.finalize_and_pack_q_boundary(
        cancel_g, fq0, fus_ptrs[0], km_c, vs_c, qbf_c, kbf_c, 0, world, used
    )
    assert torch.equal(ref_cancel_mean, km_c)


def test_qknorm_rope_sage_pack_eligibility_and_chunk_count():
    from sglang.kernels.ops.diffusion.rope.qknorm_rope_sage_pack_jit import (
        can_use_qknorm_rope_sage_pack,
        chunk_count,
    )

    assert chunk_count(1) == 1
    assert chunk_count(256) == 1
    assert chunk_count(257) == 2
    assert chunk_count(4728) == 19

    # CPU tensors must be rejected cleanly.
    q = torch.empty((64, 56, 128), dtype=torch.bfloat16)
    w = torch.ones((128,), dtype=torch.bfloat16)
    cs = torch.ones((64, 96), dtype=torch.bfloat16)
    pos = torch.arange(64, dtype=torch.int64)
    assert not can_use_qknorm_rope_sage_pack(q, q, q, w, w, cs, pos)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM12x CUDA",
)
def test_gather_final_band_quant_fp8_matches_peer_rows_and_per_token_quant():
    from sglang.kernels.ops.diffusion.rope.qknorm_rope_sage_pack_jit import (
        qknorm_rope_sage_pack_module,
    )
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.gb10_head_pipeline_kernels import (
        PeerRows,
    )

    mod = qknorm_rope_sage_pack_module()
    shard, heads, world = 4728, 56, 8
    local_heads = heads // world
    final_band = local_heads - 1
    g = torch.Generator(device="cuda").manual_seed(2026)

    for own_rank in (0, 3, 7):
        out = torch.randn((shard, heads, 128), device="cuda", dtype=torch.bfloat16, generator=g) * 2.5
        out[0].zero_()
        out[1, 0, 0] = 512.0
        recv_band = torch.randn((world, shard * 128), device="cuda", dtype=torch.bfloat16, generator=g) * 2.5
        recv_band[:, :128].zero_()

        ref_out = out.clone()
        PeerRows(
            recv_band.view(torch.int32),
            ref_out.view(shard, -1).view(torch.int32),
            shard,
            64,
            final_band * 64,
            local_heads * 64,
            own_rank,
        ).submit()
        ref_q, ref_s = sglang_per_token_quant_fp8(ref_out.reshape(shard, heads * 128))

        fus_q = torch.empty((shard, heads * 128), device="cuda", dtype=torch.float8_e4m3fn)
        fus_s = torch.empty((shard, 1), device="cuda", dtype=torch.float32)
        mod.gather_final_band_quant_fp8(
            out, recv_band, fus_q.view(torch.uint8), fus_s, own_rank, world
        )
        assert torch.equal(ref_q.view(torch.uint8), fus_q.view(torch.uint8))
        assert torch.equal(ref_s, fus_s)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM12x CUDA",
)
def test_qkv_v_amax_partials_match_in_kernel_v_amax_bit_exact():
    from sglang.kernels.ops.diffusion.rope.qknorm_rope_sage_pack_jit import (
        chunk_count,
        qknorm_rope_sage_pack_module,
    )
    from sglang.kernels.ops.gemm.gb10_cute_fp8 import fp8_cute_mm, fp8_cute_mm_v_amax

    shard, heads, world, used, eps = 4728, 56, 8, 37820, 1e-6
    n, k = 3 * heads * 128, 5376
    v_start = 2 * heads * 128
    g = torch.Generator(device="cuda").manual_seed(303)
    a = (torch.randn((shard, k), device="cuda", dtype=torch.float32, generator=g) * 4.0).to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device="cuda", dtype=torch.float32, generator=g) * 4.0).to(torch.float8_e4m3fn).T
    sa = torch.rand((shard, 1), device="cuda", dtype=torch.float32, generator=g) * 0.05 + 0.01
    # Make the 4 trailing padded rows on rank 7 deliberately dominant so any valid_m masking bug fails immediately.
    sa[4724:].fill_(100.0)
    sb = torch.rand((1, n), device="cuda", dtype=torch.float32, generator=g) * 0.05 + 0.01

    qw = torch.randn((128,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5 + 1.0
    kw = torch.randn((128,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5 + 1.0
    angles = torch.randn((shard, 48), device="cuda", dtype=torch.float32, generator=g)
    cos_sin = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16).contiguous()
    positions = torch.arange(shard, device="cuda", dtype=torch.int64)

    mod = qknorm_rope_sage_pack_module()
    local_heads = heads // world
    chunk_bytes = ghp.band_chunk_bytes(shard, 1, 128)
    per_rank = heads * (6 * 128 + 2)
    c_ref = fp8_cute_mm(a, b, sa, sb)

    # Check both interior rank (rank=1, local_used=4728) and tail-padded rank (rank=7, local_used=4724).
    for rank in (1, 7):
        local_used = max(0, min(shard, used - rank * shard))
        c_new, v_partials = fp8_cute_mm_v_amax(
            a, b, sa, sb, v_amax_start=v_start, valid_m=local_used
        )
        assert torch.equal(c_ref, c_new)

        ref_buf = c_ref.clone()
        fus_buf = c_new.clone()
        rq, rk, rv = [t.view(shard, heads, 128) for t in ref_buf.split(heads * 128, dim=-1)]
        fq, fk, fv = [t.view(shard, heads, 128) for t in fus_buf.split(heads * 128, dim=-1)]
        ref_bands = [torch.zeros((world, chunk_bytes), dtype=torch.uint8, device="cuda") for _ in range(local_heads)]
        fus_bands = [torch.zeros((world, chunk_bytes), dtype=torch.uint8, device="cuda") for _ in range(local_heads)]
        ref_ptrs = torch.tensor([x.data_ptr() for x in ref_bands], dtype=torch.int64, device="cuda")
        fus_ptrs = torch.tensor([x.data_ptr() for x in fus_bands], dtype=torch.int64, device="cuda")
        kp = torch.empty((heads, chunk_count(shard), 128), dtype=torch.float32, device="cuda")
        vp = torch.empty_like(kp)
        ref_send = torch.empty((per_rank,), dtype=torch.float32, device="cuda")
        fus_send = torch.empty((per_rank,), dtype=torch.float32, device="cuda")

        mod.kv_stats_and_q_boundary(
            rq, rk, rv, qw, kw, cos_sin, positions, ref_ptrs, kp, vp, ref_send, rank, world, used, eps
        )
        mod.kv_stats_from_v_partials_and_q_boundary(
            fq, fk, fv, qw, kw, cos_sin, positions, fus_ptrs, kp, v_partials, fus_send, rank, world, used, eps
        )
        assert torch.equal(ref_send, fus_send)
        assert torch.equal(rk, fk)
        assert torch.equal(rv, fv)
        assert torch.equal(v_partials.amax(dim=0), c_ref[:local_used, v_start:].float().abs().amax(dim=0))

    _, zero_partials = fp8_cute_mm_v_amax(a, b, sa, sb, v_amax_start=v_start, valid_m=0)
    assert float(zero_partials.abs().max().item()) == 0.0


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM12x CUDA",
)
def test_wire_to_cake_pool_matches_triton_bit_exact_including_partial_cells():
    import triton

    from sglang.kernels.ops.diffusion.rope.qknorm_rope_sage_pack_jit import (
        qknorm_rope_sage_pack_module,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.cake_prepost_kernels import (
        _pool_prequantized,
    )
    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.gb10_head_pipeline_kernels import (
        CakeOperands,
    )

    mod = qknorm_rope_sage_pack_module()
    pool_scale = (128**-0.5) * 1.4426950408889634
    g = torch.Generator(device="cuda").manual_seed(4103)

    # Includes 8-node H3, padded Q-scale slots (shard=4736, used=37820), and 7-token partial cell (used=4103).
    for shard, world, used, rank in (
        (4728, 8, 37820, 0),
        (4728, 8, 37820, 7),
        (4736, 8, 37820, 3),
        (1026, 4, 4103, 3),
    ):
        chunk_bytes = ghp.band_chunk_bytes(shard, 1, 128)
        wire = torch.randint(0, 256, (world, chunk_bytes), device="cuda", dtype=torch.uint8, generator=g)
        own = torch.randint(0, 256, (world, chunk_bytes), device="cuda", dtype=torch.uint8, generator=g)
        main = shard * 128
        qs_off = 3 * main
        q_slots = (shard + 62) // 32
        k_slots = (shard + 126) // 64
        ks_off = qs_off + q_slots * 4
        for buf in (wire, own):
            buf[:, qs_off:ks_off].view(torch.float32).copy_(
                torch.rand((world, q_slots), device="cuda", generator=g) * 0.2 + 0.01
            )
            buf[:, ks_off : ks_off + k_slots * 4].view(torch.float32).copy_(
                torch.rand((world, k_slots), device="cuda", generator=g) * 0.2 + 0.01
            )
        if used == 4103:
            # Plant adversarial 7-token partial cell where IEEE div vs div.full.f32 differs.
            own[3, ks_off : ks_off + k_slots * 4].view(torch.float32).fill_(3.0 / 128.0)
            k_view = own[3, main : 2 * main].view(torch.int8).view(shard, 128)
            k_view[shard - 8 : shard - 2, 0] = 122
            k_view[shard - 2, 0] = 73
            k_view[shard - 8 : shard - 2, 1] = 124
            k_view[shard - 2, 1] = 75

        ref_cake = CakeOperands(world, shard, 1, used, torch.device("cuda"))
        rq, rk, rv, rqs, rks = ref_cake.fill(wire, own, rank)
        blocks = triton.cdiv(used, 64)
        nq = blocks * 4
        rpq = torch.empty((1, nq, 128), device="cuda", dtype=torch.bfloat16)
        rpk = torch.empty_like(rpq)
        qp, kp = rq.permute(0, 2, 1, 3), rk.permute(0, 2, 1, 3)
        _pool_prequantized[(nq, 1)](
            qp, kp, rks, rpq, rpk,
            *qp.stride()[:3], *kp.stride()[:3], *rks.stride()[:2],
            used, 1, nq, nq, 16, 16, pool_scale, num_warps=1,
        )

        fus_cake = CakeOperands(world, shard, 1, used, torch.device("cuda"))
        fpq = torch.empty_like(rpq)
        fpk = torch.empty_like(rpk)
        mod.wire_to_cake_pool(
            wire, own,
            fus_cake.q.view(torch.uint8), fus_cake.k.view(torch.uint8), fus_cake.v.view(torch.uint8),
            fus_cake.q_scale, fus_cake.k_scale, fpq, fpk,
            shard, used, rank, pool_scale,
        )
        assert torch.equal(rq, fus_cake.q)
        assert torch.equal(rk, fus_cake.k)
        assert torch.equal(rv.view(torch.uint8), fus_cake.v.view(torch.uint8))
        assert torch.equal(rqs, fus_cake.q_scale)
        assert torch.equal(rks, fus_cake.k_scale)
        assert torch.equal(rpq, fpq)
        assert torch.equal(rpk, fpk)

        fus_dense = CakeOperands(world, shard, 1, used, torch.device("cuda"))
        mod.wire_to_cake(
            wire, own,
            fus_dense.q.view(torch.uint8), fus_dense.k.view(torch.uint8), fus_dense.v.view(torch.uint8),
            fus_dense.q_scale, fus_dense.k_scale, shard, used, rank,
        )
        assert torch.equal(rq, fus_dense.q) and torch.equal(rk, fus_dense.k)
        assert torch.equal(rv.view(torch.uint8), fus_dense.v.view(torch.uint8))
        assert torch.equal(rqs, fus_dense.q_scale) and torch.equal(rks, fus_dense.k_scale)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 12,
    reason="gather_all_bands_quant_fp8 requires SM12x CUDA",
)
def test_gather_all_bands_quant_fp8_matches_final_band_bit_exact():
    """All-band direct gather + FP8 quant must match gather_final_band_quant_fp8 bit-for-bit."""
    from sglang.kernels.ops.diffusion.rope.qknorm_rope_sage_pack_jit import (
        qknorm_rope_sage_pack_module,
    )

    mod = qknorm_rope_sage_pack_module()
    g = torch.Generator(device="cuda").manual_seed(20261215)
    for world, heads, shard, own_rank, pad_bf16 in [
        (8, 56, 256, 0, 0),
        (8, 56, 256, 5, 64),
        (4, 56, 128, 3, 0),
        (2, 28, 64, 1, 128),
    ]:
        local_heads = heads // world
        slot_bf16 = shard * 128 + pad_bf16
        full = torch.randn((shard, heads, 128), device="cuda", dtype=torch.bfloat16, generator=g)
        # Zero row exercises the scale == 0 branch.
        full[0].zero_()
        recv_bands = [
            torch.zeros((world, slot_bf16), device="cuda", dtype=torch.bfloat16)
            for _ in range(local_heads)
        ]
        for band in range(local_heads):
            for peer in range(world):
                if peer == own_rank:
                    # Poison own peer slot to confirm kernel reads own_output instead.
                    recv_bands[band][peer, : shard * 128].fill_(999.0)
                else:
                    head = peer * local_heads + band
                    recv_bands[band][peer, : shard * 128].copy_(
                        full[:, head, :].reshape(-1)
                    )

        ref_in = full.clone()
        # Poison final-band peer columns in ref_in to match gather_final_band contract.
        for peer in range(world):
            if peer != own_rank:
                ref_in[:, peer * local_heads + (local_heads - 1), :].fill_(-777.0)
        ref_q = torch.empty((shard, heads * 128), device="cuda", dtype=torch.uint8)
        ref_s = torch.empty((shard, 1), device="cuda", dtype=torch.float32)
        mod.gather_final_band_quant_fp8(
            ref_in, recv_bands[-1], ref_q, ref_s, own_rank, world
        )

        own_out = full[:, own_rank * local_heads : (own_rank + 1) * local_heads, :].contiguous()
        ptrs = torch.tensor(
            [b.data_ptr() for b in recv_bands], dtype=torch.int64, device="cuda"
        )
        got_q = torch.empty_like(ref_q)
        got_s = torch.empty_like(ref_s)
        mod.gather_all_bands_quant_fp8(
            own_out, ptrs, got_q, got_s, slot_bf16 * 2, own_rank, world
        )
        assert torch.equal(ref_q, got_q)
        assert torch.equal(ref_s, got_s)
