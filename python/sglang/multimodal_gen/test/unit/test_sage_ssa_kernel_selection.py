# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GB10 gb10_sage_cake_attn kernel selection."""

from __future__ import annotations

import builtins
import sys
import types

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
    prepared_sage_attention as psa,
)


def _clear_cache():
    psa.load_bsa_attn_sm120_blk64_sage_fwd.cache_clear()


def test_selects_gb10_sage_cake_attn_on_sm121(monkeypatch):
    _clear_cache()
    fake_kernel = object()
    fake_mod = types.ModuleType("gb10_sage_cake_attn")
    fake_mod.bsa_attn_sm120_blk64_sage_fwd = fake_kernel
    monkeypatch.setitem(sys.modules, "gb10_sage_cake_attn", fake_mod)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 1))
    try:
        assert psa.load_bsa_attn_sm120_blk64_sage_fwd() is fake_kernel
    finally:
        _clear_cache()


def test_falls_back_to_flashinfer_on_non_gb10_sm120(monkeypatch):
    _clear_cache()
    fi_kernel = object()
    fake_mod = types.ModuleType("gb10_sage_cake_attn")
    fake_mod.bsa_attn_sm120_blk64_sage_fwd = object()
    monkeypatch.setitem(sys.modules, "gb10_sage_cake_attn", fake_mod)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(psa, "_load_sm120_sage_ops", lambda: (None, fi_kernel))
    try:
        assert psa.load_bsa_attn_sm120_blk64_sage_fwd() is fi_kernel
    finally:
        _clear_cache()


def test_falls_back_when_package_missing_or_unimportable(monkeypatch):
    _clear_cache()
    fi_kernel = object()
    real_import = builtins.__import__

    def _broken_import(name, *args, **kwargs):
        if name == "gb10_sage_cake_attn":
            raise ImportError("missing _C", name="gb10_sage_cake_attn._C")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "gb10_sage_cake_attn", raising=False)
    monkeypatch.setattr(builtins, "__import__", _broken_import)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 1))
    monkeypatch.setattr(psa, "_load_sm120_sage_ops", lambda: (None, fi_kernel))
    try:
        assert psa.load_bsa_attn_sm120_blk64_sage_fwd() is fi_kernel
    finally:
        _clear_cache()


def test_quantize_sage_kv_with_stats_matches_flashinfer_quantizer(monkeypatch):
    """_quantize_sage_kv_with_stats produces the same K/V quantization as quantize_sage_qkv_sm120."""
    import pytest

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (12, 0),
        (12, 1),
    ):
        pytest.skip("requires SM120/SM121 CUDA device")
    monkeypatch.setenv("SGLANG_H3_GB10_DELIVERY", "1")

    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
        _load_sm120_sage_ops,
        _quantize_sage_kv_with_stats,
    )

    quantize_qkv = _load_sm120_sage_ops()[0]
    gen = torch.Generator(device="cuda").manual_seed(31)
    q = torch.randn((1, 4, 260, 128), device="cuda", generator=gen, dtype=torch.bfloat16)
    k = torch.randn((1, 4, 260, 128), device="cuda", generator=gen, dtype=torch.bfloat16)
    v = torch.randn((1, 4, 260, 128), device="cuda", generator=gen, dtype=torch.bfloat16)
    _, ki_ref, vf_ref, _, ks_ref, vs_ref = quantize_qkv(q, k, v)
    k_sum = k.float().sum(dim=2)
    v_amax = v.float().abs().amax(dim=2)
    res = _quantize_sage_kv_with_stats(k, v, k_sum, v_amax)
    assert res is not None
    ki, vf, ks, vs = res
    assert torch.equal(vs, vs_ref)
    assert torch.equal(vf.view(torch.uint8), vf_ref.view(torch.uint8))
    assert (ki.int() - ki_ref.int()).abs().max().item() <= 1
    assert torch.allclose(ks, ks_ref, rtol=2e-2, atol=1e-4)
