# SPDX-License-Identifier: Apache-2.0
"""H3 batched decode wiring, batching order and bit-exact output gates (CPU)."""

import logging
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
    MiniMaxH3VideoVAEConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    FastH3PipelineConfig,
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.runtime.models.vaes import minimax_h3_vae_cuda_opt
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_fast_path,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    AutoencoderKLLegacy,
    klvae,
    processor,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.batching import (
    decode_windows,
    forward_many,
    partitions,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import (
    AutoencoderKL,
)
from sglang.test.kernels.minimax_h3_vae import _h3_install_gate as _install_gate
from sglang.test.kernels.minimax_h3_vae import _h3_tiny_vae as _tiny_vae


def test_adjacent_batches_preserve_complete_sample_order_and_capacity():
    values = [torch.full((2, 3, 4), float(i)) for i in range(5)]
    calls = []

    def forward(x):
        calls.append(x.clone())
        return x + 7

    outputs = forward_many(values, forward=forward, capacity=5)
    assert [x.shape[0] for x in calls] == [4, 4, 2]
    for original, actual in zip(values, outputs):
        torch.testing.assert_close(actual, original + 7)
    values.insert(2, torch.zeros(2, 3, 5))
    assert list(partitions(values, capacity=8)) == [(0, 2), (2, 3), (3, 6)]


@pytest.mark.parametrize("limit", [0, 1, 2])
@pytest.mark.parametrize("use_head_tail", [False, True])
def test_windows_keep_time_axis_and_boundary_shapes(limit, use_head_tail):
    z = torch.arange(2 * 3 * 13).reshape(2, 3, 13, 1, 1)
    head = torch.full((2, 3, 1, 1, 1), -1) if use_head_tail else None
    tail = torch.full((2, 3, 1, 1, 1), -2) if use_head_tail else None
    calls = []

    def decode(x):
        calls.append(x.clone())
        return x.repeat_interleave(2, dim=2)

    vae = SimpleNamespace(tokens_chunk_size=3, token_overlap=1, _adaptive_decode=decode)
    outputs = dict(
        decode_windows(vae, z, head=head, tail=tail, count=4, window_limit=limit)
    )
    for index in range(4):
        expected = z[:, :, index * 3 : index * 3 + 4]
        if index == 0 and head is not None:
            expected = torch.cat([head, expected], dim=2)
        if index == 3 and tail is not None:
            expected = torch.cat([expected, tail], dim=2)
        torch.testing.assert_close(outputs[index], expected.repeat_interleave(2, dim=2))
    assert all(x.shape[0] % 2 == 0 for x in calls)
    if limit:
        assert max(x.shape[0] for x in calls) <= 2 * limit
    if use_head_tail:
        assert calls[0].shape[2] == 5 and calls[-1].shape[2] == 5


def test_config_caps_reach_the_vae_only_while_the_gate_is_on():
    config = MiniMaxH3VideoVAEConfig()
    assert (config.decoder_tile_batch, config.window_batch) == (64, 1)
    config.post_init()
    for name, value in (("decoder_tile_batch", -1), ("window_batch", True)):
        broken = MiniMaxH3VideoVAEConfig(**{name: value})
        with pytest.raises(ValueError, match=name):
            broken.post_init()
    # FastVideo's FastH3 recipe decodes all of a rank's tiles in one call.
    assert FastH3PipelineConfig().vae_config.decoder_tile_batch == 0
    assert MiniMaxH3PipelineConfig().vae_config.decoder_tile_batch == 64

    vae = _tiny_vae(decoder_tile_batch=5, window_batch=0)
    assert (vae.decoder_tile_batch, vae.window_batch) == (5, 0)
    assert vae._sgl_gate is None and vae._batch_caps() == (1, 1)
    gate = _install_gate(vae)
    assert vae._batch_caps() == (1, 1)
    with use_vae_fast_path(vae, True):
        assert gate.enabled and vae._batch_caps() == (5, 0)
    assert vae._batch_caps() == (1, 1)


def test_installer_shares_one_gate_between_attention_and_batched_decode(monkeypatch):
    monkeypatch.delenv("MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM", raising=False)
    vae = _tiny_vae(decoder_tile_batch=0)
    # The installer admits the production wrapper class; the tiny VAE stands in.
    with mock.patch(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3.MiniMaxH3VideoVAE",
        AutoencoderKLLegacy,
    ):
        assert minimax_h3_vae_cuda_opt.maybe_optimize_minimax_h3_vae(vae) is vae
    gate = vae._sgl_gate
    assert isinstance(gate, VaeFastPathGate) and not gate.enabled
    assert all(block.attn._sgl_gate is gate for block in vae.decoder.transformer_blocks)
    assert vae.decoder._sgl_gate is gate
    with use_vae_fast_path(vae, True):
        assert gate.enabled and vae._batch_caps() == (0, 1)
    assert not gate.enabled


@pytest.mark.parametrize(
    "caps,expected_batches",
    [
        # 2 windows x 9 tiles x 2 samples. Gate off: one tile of one window.
        (None, [2] * 18),
        # Both windows share a forward, then all nine tiles of the pair.
        ({"decoder_tile_batch": 0, "window_batch": 0}, [36]),
        # One window at a time, nine tiles per forward.
        ({"decoder_tile_batch": 64, "window_batch": 1}, [18, 18]),
        # Four tiles per forward, two windows per forward.
        ({"decoder_tile_batch": 4, "window_batch": 2}, [16, 16, 4]),
    ],
)
def test_batched_decode_matches_eager_on_cpu(monkeypatch, caps, expected_batches):
    vae = _tiny_vae(**(caps or {}))
    z = torch.randn(2, 4, 11, 16, 16)
    with torch.no_grad():
        eager = vae.decode_temporal(z)
    gate = _install_gate(vae)
    batches = []
    decode = vae.decode

    def recording_decode(latent):
        batches.append(int(latent.shape[0]))
        return decode(latent)

    monkeypatch.setattr(vae, "decode", recording_decode)
    with torch.no_grad(), use_vae_fast_path(vae, caps is not None):
        batched = vae.decode_temporal(z)
    assert gate.enabled is False
    assert batches == expected_batches
    torch.testing.assert_close(batched, eager, rtol=1e-4, atol=1e-4)


def _candidate_on_cpu(value, gate, sig=None):
    """Stand in for the device check so the gate logic runs on CPU tensors."""
    if sig is None:
        return gate.can_attempt_once() and not torch.is_grad_enabled()
    return gate.can_attempt(sig) and not torch.is_grad_enabled()


@pytest.mark.parametrize("bit_exact", [True, False])
def test_temporal_blend_write_restores_the_frames_on_a_mismatch(monkeypatch, bit_exact):
    vae = _tiny_vae()
    gate = BitExactFusionGate("test temporal blend", per_signature=True)
    monkeypatch.setattr(klvae, "_TEMPORAL_BLEND_FUSION", gate)
    monkeypatch.setattr(klvae, "_output_kernel_candidate", _candidate_on_cpu)
    monkeypatch.setattr(
        klvae, "can_use_minimax_h3_vae_temporal_blend_write", lambda *a, **k: True
    )

    def fake_kernel(part, overlap, *, blend_extent, out, start, count):
        blended = vae._blended_frames(part, overlap)[:, :, :count]
        out[:, :, start : start + count].copy_(blended if bit_exact else blended + 1)

    monkeypatch.setattr(klvae, "minimax_h3_vae_temporal_blend_write", fake_kernel)
    overlap = torch.randn(1, 3, 6, 8, 8)
    part = torch.randn(1, 3, 6, 8, 8)
    expected = torch.zeros(1, 3, 9, 8, 8)
    expected[:, :, 2:7] = vae._blended_frames(part, overlap)[:, :, :5]
    dec = torch.zeros(1, 3, 9, 8, 8)
    with torch.no_grad():
        vae._write_frames(dec, part, overlap, start=2, count=5)
        assert torch.equal(dec, expected)
        vae._write_frames(dec, part, None, start=2, count=5)
    expected[:, :, 2:7] = part[:, :, :5]
    assert torch.equal(dec, expected)
    assert gate.disabled is not bit_exact
    # The blend and the plain copy are separate signatures.
    assert gate.is_verified(True) is bit_exact and gate.is_verified(False) is bit_exact


def test_temporal_blend_copy_cannot_vouch_for_the_blend(monkeypatch):
    """Production writes the first window without an overlap. A kernel that
    copies correctly but blends wrongly must still be caught on the first
    blended write, so the no-overlap copy must not verify the blend path."""
    vae = _tiny_vae()
    gate = BitExactFusionGate("test temporal blend", per_signature=True)
    monkeypatch.setattr(klvae, "_TEMPORAL_BLEND_FUSION", gate)
    monkeypatch.setattr(klvae, "_output_kernel_candidate", _candidate_on_cpu)
    monkeypatch.setattr(
        klvae, "can_use_minimax_h3_vae_temporal_blend_write", lambda *a, **k: True
    )

    def copy_right_blend_wrong(part, overlap, *, blend_extent, out, start, count):
        blended = vae._blended_frames(part, overlap)[:, :, :count]
        out[:, :, start : start + count].copy_(
            blended if overlap is None else blended + 1
        )

    monkeypatch.setattr(
        klvae, "minimax_h3_vae_temporal_blend_write", copy_right_blend_wrong
    )
    first = torch.randn(1, 3, 6, 8, 8)
    second = torch.randn(1, 3, 6, 8, 8)
    dec = torch.zeros(1, 3, 12, 8, 8)
    with torch.no_grad():
        vae._write_frames(dec, first, None, start=0, count=6)
        assert gate.is_verified(False) and not gate.is_verified(True)
        vae._write_frames(dec, second, first, start=6, count=6)
    expected = torch.cat([first, vae._blended_frames(second, first)[:, :, :6]], dim=2)
    assert torch.equal(dec, expected)
    assert gate.disabled and not gate.is_verified(True)


@pytest.mark.parametrize("bit_exact", [True, False])
@pytest.mark.parametrize("runtime_owned", [False, True])
def test_denorm_kernel_runs_in_place_only_on_owned_frames(
    monkeypatch, caplog, runtime_owned, bit_exact
):
    vae = _tiny_vae()
    # warning_once caches by message, so each case needs its own gate name.
    gate = BitExactFusionGate(f"test denorm owned={runtime_owned}")
    monkeypatch.setattr(processor, "_DENORM_FUSION", gate)
    monkeypatch.setattr(processor, "_denorm_kernel_candidate", _candidate_on_cpu)
    monkeypatch.setattr(
        processor, "can_use_minimax_h3_vae_denorm_clamp", lambda *a, **k: True
    )
    seen = []

    def fake_kernel(value, *, mean, std, out=None):
        seen.append((tuple(value.shape), out is value))
        result = vae.processor._revert_tensor_eager(value, runtime_owned=False)
        if not bit_exact:
            result = result + 1
        if out is None:
            return result
        out.copy_(result)
        return out

    monkeypatch.setattr(processor, "minimax_h3_vae_denorm_clamp", fake_kernel)
    frames = torch.randn(2, 3, 4, 8, 8) * 0.6
    expected = vae.processor._revert_tensor_eager(frames.clone(), runtime_owned=False)
    with torch.no_grad(), caplog.at_level(logging.WARNING):
        result = vae.processor.revert_tensor(frames, runtime_owned=runtime_owned)
    assert torch.equal(result, expected)
    if bit_exact:
        # First sight verifies one frame out of place, then the full run follows.
        assert gate.verified and seen == [
            ((1, 3, 1, 8, 8), False),
            ((2, 3, 4, 8, 8), runtime_owned),
        ]
        # The kernel rewrites owned frames in place and allocates otherwise.
        assert (result.data_ptr() == frames.data_ptr()) is runtime_owned
    else:
        # The probe fails, nothing is written through the kernel, eager takes over.
        assert gate.disabled and seen == [((1, 3, 1, 8, 8), False)]
        assert (
            f"test denorm owned={runtime_owned} fast path is not bit-exact"
            in caplog.text
        )


def test_light_tile_rank_hands_one_tile_to_each_other_rank():
    assert klvae.tile_owners(10, 4) == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    owners = klvae.tile_owners(56, 8, light_rank=0)
    counts = [owners.count(rank) for rank in range(8)]
    assert counts == [1, 8, 8, 8, 8, 8, 8, 7]
    assert owners[0] == 0  # the light rank keeps its first tile
    # ranks with fewer round-robin tiles take first; the busiest load is unchanged
    owners = klvae.tile_owners(28, 8, light_rank=0)
    assert [owners.count(rank) for rank in range(8)] == [1, 4, 4, 4, 4, 4, 4, 3]
    assert klvae.tile_owners(56, 2, light_rank=1).count(1) == 27
    assert klvae.tile_owners(4, 1, light_rank=0) == [0, 0, 0, 0]
    # keeping none: 24 tiles on 8 ranks leave the light rank idle
    owners = klvae.tile_owners(24, 8, light_rank=0, keep=0)
    assert [owners.count(rank) for rank in range(8)] == [0, 4, 4, 4, 3, 3, 3, 3]


def test_tile_gather_places_results_by_owner(monkeypatch):
    owners = klvae.tile_owners(11, 4, light_rank=2)
    tiles = [torch.full((2,), float(index)) for index in range(11)]
    gathered = []
    for rank in range(4):
        mine = [tiles[i] for i in AutoencoderKL._local_tile_indices(None, owners, rank)]
        padded = max(owners.count(r) for r in range(4)) - len(mine)
        gathered.append(torch.stack(mine + [torch.zeros(2)] * padded))
    coordinator = SimpleNamespace(all_gather=lambda stacked, separate_tensors: gathered)
    monkeypatch.setattr(klvae, "get_tile_parallel_state", lambda: (2, 4))
    monkeypatch.setattr(
        klvae, "get_decode_parallel_group_coordinator", lambda: coordinator
    )
    mine = [tiles[i] for i in AutoencoderKL._local_tile_indices(None, owners, 2)]
    results = AutoencoderKL._all_gather_tiled_results(None, mine, owners)
    assert [int(t[0]) for t in results] == list(range(11))


def test_a_rank_without_tiles_joins_the_gather_with_their_shape(monkeypatch):
    owners = klvae.tile_owners(6, 4, light_rank=0, keep=0)
    assert 0 not in owners
    tiles = [torch.full((2, 3), float(index)) for index in range(6)]
    sent = []

    def all_gather(stacked, separate_tensors):
        sent.append(stacked)
        gathered = [stacked]
        for rank in range(1, 4):
            mine = [tiles[i] for i, owner in enumerate(owners) if owner == rank]
            mine += [torch.zeros(2, 3)] * (len(sent[0]) - len(mine))
            gathered.append(torch.stack(mine))
        return gathered

    coordinator = SimpleNamespace(all_gather=all_gather)
    monkeypatch.setattr(klvae, "get_tile_parallel_state", lambda: (0, 4))
    monkeypatch.setattr(
        klvae, "get_decode_parallel_group_coordinator", lambda: coordinator
    )
    results = AutoencoderKL._all_gather_tiled_results(
        None, [], owners, lambda: torch.empty(2, 3)
    )
    assert sent[0].shape == (2, 2, 3)
    assert [int(t[0, 0]) for t in results] == list(range(6))
    with pytest.raises(ValueError):
        AutoencoderKL._all_gather_tiled_results(None, [], owners)


def test_decoded_tile_like_decodes_each_latent_shape_once():
    calls = []

    def decode(tile):
        calls.append(tuple(tile.shape))
        return torch.zeros(tile.shape[0], 3, 4 * tile.shape[2], 16, 16)

    vae = SimpleNamespace(decode=decode, _decoded_tile_specs={})
    tile = torch.zeros(1, 24, 7, 1, 1)
    for _ in range(3):
        like = AutoencoderKL._decoded_tile_like(vae, tile)
        assert like.shape == (1, 3, 28, 16, 16) and like.dtype == torch.float32
    assert calls == [(1, 24, 7, 1, 1)]


def test_light_tile_budget_spends_the_tiles_handed_off():
    # a budget of one lightens one decode (ROCm's audio-first order)
    vae = SimpleNamespace(light_tile_rank=0, light_tile_budget=1, light_tile_keep=1)
    assert AutoencoderKL._decode_tile_owners(vae, 56, 8).count(0) == 1
    assert AutoencoderKL._decode_tile_owners(vae, 56, 8) == klvae.tile_owners(56, 8)
    # 24 tiles: rank 0 keeps one of its three until five handed-off tiles are spent
    vae = SimpleNamespace(light_tile_rank=0, light_tile_budget=5, light_tile_keep=1)
    for _ in range(3):
        assert AutoencoderKL._decode_tile_owners(vae, 24, 8).count(0) == 1
    assert vae.light_tile_budget == -1
    assert AutoencoderKL._decode_tile_owners(vae, 24, 8) == klvae.tile_owners(24, 8)


def test_window_group_minimizes_busiest_rank_tiles_per_window():
    # Evenly divisible -> no grouping needed.
    assert AutoencoderKL._window_group(16, 8) == 1
    assert AutoencoderKL._window_group(12, 4) == 1
    assert AutoencoderKL._window_group(12, 1) == 1
    # 12 tiles / 8 ranks: G=1 -> 2.0/win, G=2 -> 3/2 = 1.5/win.
    assert AutoencoderKL._window_group(12, 8) == 2
    # 28 tiles / 8 ranks: G=1 -> 4.0/win, G=2 -> 7/2 = 3.5/win.
    assert AutoencoderKL._window_group(28, 8) == 2
    # 10 tiles / 8 ranks: G=1 -> 2.0, G=2 -> 1.5, G=3 -> 4/3=1.33, G=4 -> 5/4=1.25.
    assert AutoencoderKL._window_group(10, 8) == 4


def test_tiles_fp16_env_and_empty_rank_placeholder_dtype(monkeypatch):
    monkeypatch.delenv("SGLANG_H3_VAE_TILE_FP16", raising=False)
    monkeypatch.delenv("SGLANG_H3_GB10_DELIVERY", raising=False)
    assert not klvae.tiles_fp16()
    monkeypatch.setenv("SGLANG_H3_GB10_DELIVERY", "1")
    assert klvae.tiles_fp16()
    monkeypatch.setenv("SGLANG_H3_VAE_TILE_FP16", "0")
    assert not klvae.tiles_fp16()
    monkeypatch.setenv("SGLANG_H3_VAE_TILE_FP16", "1")
    assert klvae.tiles_fp16()

    vae = SimpleNamespace(
        decode=lambda t: torch.zeros(t.shape[0], 3, 4 * t.shape[2], 16, 16),
        _decoded_tile_specs={},
    )
    like = AutoencoderKL._decoded_tile_like(
        vae, torch.zeros(1, 24, 7, 1, 1), dtype=torch.float16
    )
    assert like.shape == (1, 3, 28, 16, 16) and like.dtype == torch.float16


def test_feedforward_swiglu_uninterleave_fallback_and_state_dict_reset():
    """After in-place w1 SwiGLU reorder, fallback, post-pack state_dict round-trip, and partial load_state_dict stay canonical."""
    from sglang.kernels.ops.gemm.gb10_cute_fp16 import (
        swiglu_interleave_order,
        swiglu_uninterleave,
        swiglu_uninterleave_rows,
    )
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module import (
        FeedForward,
    )

    torch.manual_seed(17)
    ff = FeedForward(dim=128, mult=1, activation_fn="silu", bias=True, use_gated=True).eval()
    x = torch.randn(2, 5, 128)
    with torch.no_grad():
        ref = ff(x)

    order = swiglu_interleave_order(ff.w1.weight.shape[0], ff.w1.weight.device)
    canonical_w1 = ff.w1.weight.data.clone()
    canonical_b1 = ff.w1.bias.data.clone()
    ff.w1.weight.data.copy_(ff.w1.weight.data[order])
    ff.w1.bias.data.copy_(ff.w1.bias.data[order])
    ff._w1_swiglu_reordered = True

    with torch.no_grad():
        fallback_out = ff(x)
    torch.testing.assert_close(fallback_out, ref, atol=1e-5, rtol=1e-5)

    # Round-trip sanity on swiglu_uninterleave and swiglu_uninterleave_rows.
    v = torch.arange(256, dtype=torch.float32).view(1, 256)
    assert torch.equal(swiglu_uninterleave(v[:, order]), v)
    assert torch.equal(swiglu_uninterleave_rows(ff.w1.weight.data), canonical_w1)
    assert torch.equal(swiglu_uninterleave_rows(ff.w1.bias.data), canonical_b1)

    # state_dict() taken AFTER interleaving exports canonical checkpoint weights.
    exported = {k: v.clone() for k, v in ff.state_dict().items()}
    assert torch.equal(exported["w1.weight"], canonical_w1)
    assert torch.equal(exported["w1.bias"], canonical_b1)
    assert ff._w1_swiglu_reordered  # live weights remain packed

    # Partial load_state_dict (w2-only) restores w1 to canonical layout cleanly.
    ff.load_state_dict({"w2.bias": exported["w2.bias"]}, strict=False)
    assert not ff._w1_swiglu_reordered
    assert torch.equal(ff.w1.weight.data, canonical_w1)
    assert torch.equal(ff.w1.bias.data, canonical_b1)
    with torch.no_grad():
        torch.testing.assert_close(ff(x), ref, atol=1e-5, rtol=1e-5)

    # Full post-pack checkpoint round-trip into a fresh FeedForward matches reference.
    ff2 = FeedForward(dim=128, mult=1, activation_fn="silu", bias=True, use_gated=True).eval()
    ff2.load_state_dict(exported)
    with torch.no_grad():
        torch.testing.assert_close(ff2(x), ref, atol=1e-5, rtol=1e-5)

    # Runtime weight update via WeightsUpdater.load_weights_into_model after
    # assign=True parameter replacement and dtype cast with distinct replacement
    # weights must restore canonical layout and apply the new weights.
    from sglang.multimodal_gen.runtime.post_training.weights_updater import (
        load_weights_into_model,
    )

    ff.load_state_dict(exported, assign=True)
    ff.to(dtype=torch.bfloat16)
    x_bf16 = x.to(dtype=torch.bfloat16)
    new_w1 = torch.randn_like(ff.w1.weight) * 0.1
    ff_expected = FeedForward(
        dim=128, mult=1, activation_fn="silu", bias=True, use_gated=True
    ).eval()
    ff_expected.load_state_dict(
        {**exported, "w1.weight": new_w1.to(dtype=torch.float32)}
    )
    ff_expected.to(dtype=torch.bfloat16)
    with torch.no_grad():
        expected_updated = ff_expected(x_bf16)

    # Emulate packing (including loader rebinding on replaced Parameter objects).
    ff.w1.weight.data.copy_(ff.w1.weight.data[order])
    ff.w1.weight.weight_loader = ff._load_w1_param
    ff.w1.bias.data.copy_(ff.w1.bias.data[order])
    ff.w1.bias.weight_loader = ff._load_w1_param
    ff._w1_swiglu_reordered = True
    load_weights_into_model(
        [("w1.weight", new_w1.float())],
        dict(ff.named_parameters()),
        module_name="FeedForward",
    )
    assert not ff._w1_swiglu_reordered
    assert torch.equal(ff.w1.weight.data, new_w1)
    assert torch.equal(ff.w1.bias.data, canonical_b1.to(dtype=torch.bfloat16))
    with torch.no_grad():
        torch.testing.assert_close(ff(x_bf16), expected_updated, atol=1e-2, rtol=1e-2)

    # Enclosing TransformerBlock must allow fused SwiGLU only when fused_norm=True and no offload hooks exist.
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
        base_module as bm,
    )

    block = bm.TransformerBlock(
        heads=2,
        dim_head=64,
        embed_dim=128,
        norm_type="rms_norm",
        ffn_activation_fn="silu",
        ffn_use_gated=True,
        use_scale=True,
        bias=True,
    ).eval()
    seen_allow: list[bool] = []
    block.attn.forward = lambda h, rope: h
    block.ff.forward = lambda h, *, defer_bias=False, allow_fused_swiglu=False: (
        seen_allow.append(allow_fused_swiglu) or ((h, None) if defer_bias else h)
    )
    with (
        mock.patch.object(bm.diffusion_ops, "h3_vae_rmsnorm", lambda h, w, eps, dt=None: h),
        mock.patch.object(
            bm.diffusion_ops,
            "h3_vae_scale_add_rmsnorm",
            lambda res, x_, sc, w, eps, out_dtype=None, bias=None: (res, x_),
        ),
        torch.no_grad(),
    ):
        block(x, None, fused_norm=False)
        block(x, None, fused_norm=True)
        hook = block.register_forward_pre_hook(lambda m, inp: None)
        try:
            block(x, None, fused_norm=True)
        finally:
            hook.remove()
    assert seen_allow == [False, True, False]


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (12, 1),
    reason="GB10 CuTe FP16 SwiGLU GEMM requires SM121 CUDA",
)
def test_gb10_cute_fp16_swiglu_matches_reference_dynamic_m():
    """Fused CuTe FP16 GEMM+bias+SwiGLU compiles once for dynamic M and matches unfused FP16 linear + rounded SwiGLU."""
    from sglang.kernels.ops.activation.activation import (
        silu_and_mul_with_activation_rounding,
    )
    from sglang.kernels.ops.gemm import gb10_cute_fp16 as g
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.base_module import (
        FeedForward,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(20261215)
    n, k = 1024, 256
    w = (torch.randn((n, k), device=device, dtype=torch.float16, generator=gen) * 0.05).contiguous()
    b = (torch.randn((n,), device=device, dtype=torch.float16, generator=gen) * 0.1).contiguous()
    order = g.swiglu_interleave_order(n, device)
    w_int = w[order].contiguous()
    b_int = b[order].contiguous()

    # Exact activation-rounding check via zero GEMM input + bias-only gate=1.0, up=5.0:
    # rounded SiLU produces 3.654296875; delayed rounding would produce 3.65625.
    a_zero = torch.zeros((512, k), device=device, dtype=torch.float16)
    b_exact = torch.cat(
        [
            torch.ones((n // 2,), device=device, dtype=torch.float16),
            torch.full((n // 2,), 5.0, device=device, dtype=torch.float16),
        ]
    )
    got_exact = g.fp16_cute_mm_swiglu(a_zero, w_int, b_exact[order].contiguous())
    ref_exact = silu_and_mul_with_activation_rounding(
        torch.nn.functional.linear(a_zero, w, b_exact)
    )
    assert torch.equal(got_exact, ref_exact)

    for use_bias in (True, False):
        compiled_before = len(g._COMPILED)
        for m in (513, 5391, 7188):
            a = torch.randn((m, k), device=device, dtype=torch.float16, generator=gen).contiguous()
            ref_lin = torch.nn.functional.linear(a, w, b if use_bias else None)
            ref = silu_and_mul_with_activation_rounding(ref_lin)
            got = g.fp16_cute_mm_swiglu(a, w_int, b_int if use_bias else None)
            assert got.shape == ref.shape and got.dtype == torch.float16
            # FP32 K-accumulation order differs by at most 1-2 FP16 ULP (~1e-3).
            torch.testing.assert_close(got, ref, atol=2e-3, rtol=2e-3)
        # Dynamic M shares a single compiled entry across all M values (after initial build).
        assert len(g._COMPILED) <= compiled_before + 1

    # End-to-end FeedForward check (parameters still have requires_grad=True under eval/no_grad).
    ff = FeedForward(dim=256, mult=2, activation_fn="silu", bias=True, use_gated=True).to(
        device=device, dtype=torch.float16
    ).eval()
    x_big = torch.randn((3, 200, 256), device=device, dtype=torch.float16, generator=gen)
    x_small = torch.randn((1, 16, 256), device=device, dtype=torch.float16, generator=gen)
    with torch.no_grad():
        ref_big = ff.w2(silu_and_mul_with_activation_rounding(ff.w1(x_big)))
        ref_small = ff.w2(silu_and_mul_with_activation_rounding(ff.w1(x_small)))

        got_big = ff(x_big, allow_fused_swiglu=True)
        assert ff._w1_swiglu_reordered
        got_small = ff(x_small, allow_fused_swiglu=True)
        got_exact_gate = ff(x_big, allow_fused_swiglu=False)
    torch.testing.assert_close(got_big, ref_big, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(got_small, ref_small, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(got_exact_gate, ref_big, atol=2e-3, rtol=2e-3)
