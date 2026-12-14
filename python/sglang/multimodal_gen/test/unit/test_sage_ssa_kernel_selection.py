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
