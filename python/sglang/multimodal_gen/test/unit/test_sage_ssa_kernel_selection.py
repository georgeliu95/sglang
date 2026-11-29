"""The CAKE Sage entry point: gb10_sage_cake_attn's on a GB10 that has it, else FlashInfer's."""

import sys
import types

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
    sage_sm120,
)


def _flashinfer_kernel(*args, **kwargs):
    raise AssertionError("not called")


def _gb10_kernel(*args, **kwargs):
    raise AssertionError("not called")


@pytest.fixture
def loader(monkeypatch):
    monkeypatch.setattr(sage_sm120, "_flashinfer_sage_fwd", lambda: _flashinfer_kernel)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    sage_sm120.load_bsa_attn_sm120_blk64_sage_fwd.cache_clear()
    yield sage_sm120.load_bsa_attn_sm120_blk64_sage_fwd
    sage_sm120.load_bsa_attn_sm120_blk64_sage_fwd.cache_clear()


def _install(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "gb10_sage_cake_attn", module)


def _gb10_package():
    module = types.ModuleType("gb10_sage_cake_attn")
    module.bsa_attn_sm120_blk64_sage_fwd = _gb10_kernel
    return module


def test_gb10_with_the_package_uses_it(monkeypatch, loader):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 1))
    _install(monkeypatch, _gb10_package())
    assert loader() is _gb10_kernel


def test_gb10_without_the_package_falls_back_to_flashinfer(monkeypatch, loader):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 1))
    _install(monkeypatch, None)  # import raises ImportError(name="gb10_sage_cake_attn")
    assert loader() is _flashinfer_kernel


def test_other_devices_keep_flashinfer(monkeypatch, loader):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    _install(monkeypatch, _gb10_package())
    assert loader() is _flashinfer_kernel


def test_a_package_that_does_not_load_falls_back(monkeypatch, loader):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 1))
    broken = types.ModuleType("gb10_sage_cake_attn")

    def missing(name):
        raise ImportError("no _C", name="gb10_sage_cake_attn._C")

    broken.__getattr__ = missing
    _install(monkeypatch, broken)
    assert loader() is _flashinfer_kernel
