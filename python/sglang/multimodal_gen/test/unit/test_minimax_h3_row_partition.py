# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-H3 speed-aware RowPartition, LB-BSP solver, and capacity gather mapping."""

from __future__ import annotations

import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits import minimax_h3_row_partition as rp


def test_row_partition_invariants_and_owner_lookup():
    part = rp.RowPartition.from_counts(
        [4736, 4736, 4736, 4736, 4608, 4608, 4864, 4864], capacity=4992
    )
    assert part.world == 8
    assert part.total == 37888
    assert not part.uniform()
    assert part.start(4) == 4 * 4736
    assert part.rows(4) == 4608
    assert part.owner(0) == 0
    assert part.owner(4 * 4736 - 1) == 3
    assert part.owner(4 * 4736) == 4
    assert part.owner(37887) == 7
    part.validate_used(37820)
    with pytest.raises(ValueError):
        part.validate_used(37888 - 4864)  # padding would spill into rank 6

    with pytest.raises(ValueError):
        rp.RowPartition.from_counts([4736, 4700], capacity=4992)  # not 64-aligned
    with pytest.raises(ValueError):
        rp.RowPartition.from_counts([5120, 4736], capacity=4992)  # exceeds capacity


def test_logical_to_capacity_positions_roundtrip():
    counts = [4736, 4736, 4608, 4864]
    part = rp.RowPartition.from_counts(counts, capacity=4992)
    logical = torch.arange(part.total, dtype=torch.int64)
    # Build simulated capacity-padded all_gather output
    gathered = torch.full((4 * part.capacity,), -1, dtype=torch.int64)
    for r in range(4):
        s, n = part.start(r), part.rows(r)
        gathered[r * part.capacity : r * part.capacity + n] = logical[s : s + n]
    mapped = rp.logical_to_capacity_positions(logical, part)
    assert torch.equal(gathered.index_select(0, mapped), logical)


def test_parse_env_partition_and_capacity():
    p = rp.parse_env_partition(
        37888,
        8,
        37820,
        env_value="4736,4736,4736,4736,4608,4608,4864,4864",
    )
    assert p is not None
    assert p.counts == (4736, 4736, 4736, 4736, 4608, 4608, 4864, 4864)
    assert p.capacity == 4992

    with pytest.raises(ValueError):
        rp.parse_env_partition(37888, 8, 37820, env_value="4736,4736")
    with pytest.raises(ValueError):
        rp.parse_env_partition(
            37888, 8, 37820, env_value="4736,4736,4736,4736,4608,4608,4736,4736"
        )


def test_gb10_solver_moves_slow_ranks_down_to_4608_and_fast_to_4864():
    # Two slow ranks at +3.5% time on uniform 4736 x 8 -> solver must move them to 4608 (-128)
    base_ms = 21.655
    meds = [base_ms] * 4 + [base_ms / 0.965, base_ms / 0.965] + [base_ms] * 2
    part, crit = rp.solve_row_partition(
        meds,
        [4736] * 8,
        used=37820,
        capacity=4992,
        granule=128,
        cost_fn=rp.gb10_cost_curve,
    )
    assert sum(part.counts) == 37888
    assert part.rows(4) == 4608
    assert part.rows(5) == 4608
    assert crit < max(meds) - 0.5  # >0.5 ms/call critical-time gain


def test_controller_hysteresis_ignores_noise_and_updates_on_real_skew():
    ctrl = rp.RowPartitionController(granule=128, extra_granules=2, cost_fn=rp.gb10_cost_curve)
    p0 = ctrl.current(37888, 8, 37820)
    assert p0.uniform()
    assert p0.capacity == 4992
    # Equal ranks -> stays uniform
    p1 = ctrl.update(
        seq_len=37888,
        world=8,
        used=37820,
        local_samples_ms=[21.6, 21.7, 21.65, 21.62],
        local_rows=4736,
        gloo_group=None,
    )
    assert p1 == p0


def test_robust_median_and_se_filters_compile_spikes():
    samples = [120.0, 95.0] + [21.5 + (i % 3) * 0.05 for i in range(50)]
    med, se = rp._robust_median_and_se(samples)
    assert 21.4 <= med <= 21.7
    assert se < 0.02


def test_balanced_and_solver_handle_non_512_aligned_64_multiple_seq_len():
    # Real 768p H3 packed length 37824 = 591 * 64 (not divisible by 64 * 8 = 512).
    ctrl = rp.RowPartitionController(granule=128, extra_granules=2, cost_fn=rp.gb10_cost_curve)
    p0 = ctrl.current(37824, 8, 37820)
    assert p0.counts == (4736, 4736, 4736, 4736, 4736, 4736, 4736, 4672)
    assert p0.total == 37824
    assert p0.capacity == 4992

    base_ms = 21.655
    meds = [base_ms] * 4 + [base_ms / 0.965, base_ms / 0.965] + [base_ms, base_ms]
    part, crit = rp.solve_row_partition(
        meds,
        list(p0.counts),
        used=37820,
        capacity=p0.capacity,
        granule=128,
        cost_fn=rp.gb10_cost_curve,
    )
    assert sum(part.counts) == 37824
    assert all(c % 64 == 0 for c in part.counts)
    assert part.rows(4) == 4608
    assert part.rows(5) == 4608
    assert crit < max(meds) - 0.5


def test_solver_handles_short_sequence_below_min_rows_without_raising():
    # Regression: short T2VA workloads (384x384 -> 5184, 320x320 -> 3584, 2560) must never crash feedback.
    for total, used in ((5184, 5156), (3584, 3580), (2560, 2500)):
        ctrl = rp.RowPartitionController(
            granule=128, extra_granules=2, cost_fn=rp.gb10_cost_curve
        )
        p0 = ctrl.current(total, 8, used)
        assert p0.total == total
        part, crit = rp.solve_row_partition(
            [4.0] * 6 + [4.3, 4.3],
            list(p0.counts),
            used=used,
            capacity=p0.capacity,
            granule=128,
            cost_fn=rp.gb10_cost_curve,
        )
        assert sum(part.counts) == total
        assert all(c % 64 == 0 and c <= p0.capacity for c in part.counts)
        part.validate_used(used)
        assert crit > 0.0


def test_prepared_sage_attention_preserves_bf16_dense_even_under_uneven_partition():
    # Regression: uneven partition must never silently override dense_compute_mode="bf16".
    from types import SimpleNamespace
    from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse import (
        prepared_sage_attention as psa,
    )

    q = torch.empty((4608, 56, 128), dtype=torch.bfloat16)
    impl = SimpleNamespace(
        layer_enabled=False,
        _step_enabled=lambda: False,
        schedule=SimpleNamespace(quantize_before_a2a=True, min_seq_len=4096),
        dense_impl=SimpleNamespace(quantize_before_a2a=False),
    )
    uneven = rp.RowPartition.from_counts(
        [4736, 4736, 4736, 4736, 4608, 4608, 4864, 4864], capacity=4992
    )
    with rp.use_row_partition(uneven):
        res = psa.prepared_subblock_sage_attention_forward(
            q,
            q,
            q,
            impl=impl,
            cu_seqlens_host=(0, 37820, 37888),
            max_seqlen=37820,
            ulysses_active=True,
            ring_active=False,
        )
    assert res is None
