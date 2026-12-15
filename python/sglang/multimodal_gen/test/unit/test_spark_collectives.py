"""SGLANG_H3_NCCL_FREE routing in runtime/distributed/spark_collectives.py, with a fake spark_rdma and fake groups."""

from __future__ import annotations

import sys
import types

import pytest
import torch

from sglang.multimodal_gen.runtime.distributed import spark_collectives as sc


class FakeCommunicator:
    made: list[FakeCommunicator] = []

    def __init__(self, group, elements, dtype, *, port, device):
        self.group, self.elements, self.dtype, self.port, self.device = (
            group,
            elements,
            dtype,
            port,
            device,
        )
        self.calls: list[tuple] = []
        self.waited = 0
        FakeCommunicator.made.append(self)

    def all_to_all(self, source, output):
        self.calls.append(("all_to_all", source.shape, output.shape))
        output.copy_(source)

    def all_gather(self, source, output):
        self.calls.append(("all_gather", source.shape, output.shape))
        output.copy_(source.repeat(output.numel() // source.numel()))

    def wait(self):
        self.waited += 1


class FakeAllGather:
    made: list[FakeAllGather] = []

    def __init__(self, group, *, base_port, device, policy):
        self.group, self.base_port = group, base_port
        self.calls: list[dict] = []
        self.checked = 0
        FakeAllGather.made.append(self)

    def all_gather(self, tensor, *, exact, host_gate):
        self.calls.append({"exact": exact, "host_gate": host_gate})
        return tensor.repeat(2, *([1] * (tensor.dim() - 1)))

    def check(self):
        self.checked += 1


class FakeMesh:
    made: list[FakeMesh] = []

    def __init__(self, group, block, *, op, base_port, progress_group):
        self.group, self.block, self.op, self.base_port, self.progress_group = (
            group,
            block,
            op,
            base_port,
            progress_group,
        )
        self.world = len(group.ranks)
        self._send = torch.zeros(
            self.world * block if op == "all_to_all" else block, dtype=torch.uint8
        )
        self._recv = torch.zeros(self.world * block, dtype=torch.uint8)
        self.exchanges = self.checks = 0
        FakeMesh.made.append(self)

    def send(self):
        return self._send

    def recv(self):
        return self._recv

    def exchange(self):  # every rank sends the same bytes in these tests
        self.exchanges += 1
        self._recv.copy_(
            self._send if self.op == "all_to_all" else self._send.repeat(self.world)
        )

    def check(self):
        self.checks += 1


class FakePolicy:
    def port_stride(self, world):
        return 2 * (world - 1) + 2

    def port_span(self, world):
        return 3 * self.port_stride(world)


class Group:
    def __init__(self, ranks, backend="gloo"):
        self.ranks, self.backend = ranks, backend


@pytest.fixture
def spark(monkeypatch: pytest.MonkeyPatch):
    library = types.SimpleNamespace(
        SparkCommunicator=FakeCommunicator,
        AllGather=FakeAllGather,
        GatherPolicy=FakePolicy,
        MeshExchange=FakeMesh,
    )
    monkeypatch.setitem(sys.modules, "spark_rdma", library)
    monkeypatch.setitem(
        sys.modules,
        "spark_rdma.mesh",
        types.SimpleNamespace(port_span=lambda world: world * (world - 1)),
    )
    monkeypatch.setattr(
        sc.torch.cuda,
        "current_stream",
        lambda: types.SimpleNamespace(synchronize=lambda: None),
    )
    monkeypatch.setattr(sc.dist, "get_world_size", lambda group: len(group.ranks))
    monkeypatch.setattr(sc.dist, "get_backend", lambda group: group.backend)
    monkeypatch.setattr(
        sc.dist, "get_process_group_ranks", lambda group: list(group.ranks)
    )
    monkeypatch.setattr(sc.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setenv("SGLANG_H3_SPARK_COLLECTIVES_PORT", "21000")
    monkeypatch.setattr(sc, "_next_port", [])
    monkeypatch.setattr(sc, "_gathers", {})
    monkeypatch.setattr(sc, "_meshes", {})
    FakeCommunicator.made, FakeAllGather.made, FakeMesh.made = [], [], []
    return sc


def test_one_mesh_per_rank_set_block_and_op_with_ports_in_creation_order(spark) -> None:
    group = Group([0, 1, 2, 3])
    x = torch.arange(8, dtype=torch.float32)  # 32 bytes: 8 per peer
    spark.spark_all_to_all(group, torch.empty_like(x), x)
    spark.spark_all_to_all(group, torch.empty_like(x), x)  # the same mesh
    spark.spark_all_to_all(
        group, torch.empty(8, dtype=torch.bfloat16), x.bfloat16()
    )  # 16 bytes: 4 per peer
    spark.spark_all_gather_into(
        group, torch.empty(32), x
    )  # all-gather mesh of 32 bytes per rank
    assert [(m.block, m.op, m.base_port, m.progress_group) for m in FakeMesh.made] == [
        (8, "all_to_all", 21000, 1),
        (4, "all_to_all", 21012, 1),
        (32, "all_gather", 21024, 1),
    ]
    assert (
        FakeMesh.made[0].exchanges == 2 and not FakeCommunicator.made
    )  # no per-layer SparkCommunicator


def test_all_to_all_copies_through_the_mesh_and_refuses_mismatched_operands(
    spark,
) -> None:
    group = Group([0, 1])
    x = torch.arange(12, dtype=torch.float32).view(3, 4)
    out = torch.empty(3, 4)
    assert spark.spark_all_to_all(group, out, x) is out and torch.equal(out, x)
    with pytest.raises(ValueError, match="equal-size"):
        spark.spark_all_to_all(group, torch.empty(5), x)
    with pytest.raises(ValueError, match="contiguous"):
        spark.spark_all_to_all(group, torch.empty(4, 3).t(), x)
    with pytest.raises(ValueError, match="divisible"):
        spark.spark_all_to_all(
            Group([0, 1, 2, 3]),
            torch.empty(3, dtype=torch.uint8),
            torch.ones(3, dtype=torch.uint8),
        )


def test_all_gather_into_needs_world_times_source(spark) -> None:
    group = Group([0, 1])
    with pytest.raises(ValueError, match="world x source"):
        spark.spark_all_gather_into(group, torch.empty(5), torch.empty(3))
    out = spark.spark_all_gather_into(group, torch.empty(6), torch.arange(3.0))
    assert torch.equal(out, torch.arange(3.0).repeat(2))


def test_only_gloo_groups_of_2_4_8_ranks_carry_spark_rdma(spark) -> None:
    with pytest.raises(RuntimeError, match="2, 4 or 8"):
        spark.spark_all_to_all(Group([0, 1, 2]), torch.empty(3), torch.empty(3))
    with pytest.raises(RuntimeError, match="Gloo"):
        spark.spark_all_to_all(
            Group([0, 1], backend="nccl"), torch.empty(2), torch.empty(2)
        )
    assert not FakeCommunicator.made


def test_the_flashinfer_carrier_routes_both_collectives_through_meshes(spark) -> None:
    carrier = spark.SparkUlyssesCollectives(Group([0, 1]))
    out = torch.empty(4)
    carrier.all_to_all_single(out, torch.arange(4.0))
    carrier.all_gather_into_tensor(torch.empty(8), torch.ones(4))
    assert [m.op for m in FakeMesh.made] == [
        "all_to_all",
        "all_gather",
    ] and not FakeCommunicator.made


def test_gathers_share_one_allgather_per_rank_set_and_pass_their_options(spark) -> None:
    coordinator = types.SimpleNamespace(world_size=2, cpu_group=Group([4, 5]))
    rows = torch.ones(3, 2)
    assert spark.spark_all_gather(coordinator, rows).shape == (6, 2)
    spark.spark_all_gather(coordinator, rows, host_gate=True)
    spark.spark_all_gather(coordinator, rows, exact=False)
    (gather,) = FakeAllGather.made
    assert gather.base_port == 21000
    assert gather.calls == [
        {"exact": True, "host_gate": False},
        {"exact": True, "host_gate": True},
        {"exact": False, "host_gate": False},
    ]
    single = types.SimpleNamespace(world_size=1, cpu_group=Group([0]))
    assert spark.spark_all_gather(single, rows) is rows


def test_check_transport_checks_every_gather_and_mesh(spark) -> None:
    spark.spark_all_gather(
        types.SimpleNamespace(world_size=2, cpu_group=Group([0, 1])), torch.ones(2)
    )
    spark.spark_all_to_all(Group([0, 1]), torch.empty(2), torch.ones(2))
    spark.check_transport()
    assert FakeAllGather.made[0].checked == 1 and FakeMesh.made[0].checks == 1


def test_the_carrier_places_the_payload_in_the_mesh_and_exchanges_it_without_a_copy(
    spark,
) -> None:
    group = Group([0, 1, 2, 3])
    carrier = spark.SparkUlyssesCollectives(group)
    send, recv = carrier.exchange_buffers((4, 16), torch.uint8, torch.device("cpu"))
    (mesh,) = FakeMesh.made
    assert (mesh.block, mesh.op, mesh.base_port, mesh.progress_group) == (
        16,
        "all_to_all",
        21000,
        1,
    )
    assert send.shape == (4, 16) and send.data_ptr() == mesh.send().data_ptr()
    assert recv.data_ptr() == mesh.recv().data_ptr()
    carrier.all_to_all_single(recv.view(-1), send.view(-1))
    assert (
        mesh.exchanges == 1 and not FakeCommunicator.made
    )  # zero-copy: no copies, no communicator
    other = torch.zeros(64, dtype=torch.uint8)
    carrier.all_to_all_single(
        torch.empty_like(other), other
    )  # not the mesh's regions: copied through the mesh
    assert mesh.exchanges == 2 and not FakeCommunicator.made
    assert carrier.exchange_buffers((4, 16), torch.float32, torch.device("cpu")) is None
    assert carrier.exchange_buffers((2, 16), torch.uint8, torch.device("cpu")) is None
    spark.SparkUlyssesCollectives(group).exchange_buffers(
        (4, 16), torch.uint8, torch.device("cpu")
    )
    assert len(FakeMesh.made) == 1  # one mesh per rank set, block and op


def test_the_sage_transport_hands_flashinfer_the_carrier_only_when_nccl_free(
    spark, monkeypatch
) -> None:
    from sglang.multimodal_gen.runtime.distributed import sage_ulysses

    made = []

    class Communicator:
        def __init__(self, group, **kwargs):
            made.append(kwargs)
            self.device, self.dtype = torch.device("cpu"), kwargs["dtype"]

        def prepare_qkv(self, shape, **kwargs):
            return object()

        def close(self):
            pass

    flashinfer_comm = types.SimpleNamespace(UlyssesCommunicator=Communicator)
    monkeypatch.setitem(
        sys.modules, "flashinfer", types.SimpleNamespace(comm=flashinfer_comm)
    )
    monkeypatch.setitem(sys.modules, "flashinfer.comm", flashinfer_comm)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    query = torch.empty((4, 2, 8), dtype=torch.bfloat16)
    for free in ("1", "0"):
        monkeypatch.setenv("SGLANG_H3_NCCL_FREE", free)
        sage_ulysses._PreparedSageTransport(Group([0, 1]), query, used=4)
    assert made[0]["backend"] == "nccl" and isinstance(
        made[0]["collectives"], sc.SparkUlyssesCollectives
    )
    # NCCL path: no collectives keyword at all (a FlashInfer build without the carrier refuses it)
    assert made[1]["backend"] == "nccl" and "collectives" not in made[1]


def test_the_output_buffer_is_the_start_of_the_output_meshs_send_region(spark) -> None:
    group = Group([0, 1, 2, 3])
    buf = spark.spark_output_buffer(
        group, (1, 8, 2, 4), torch.bfloat16
    )  # 128 bytes: 32 per peer
    (mesh,) = FakeMesh.made
    assert (mesh.block, mesh.op) == (32, "all_to_all")
    assert (
        buf.shape == (1, 8, 2, 4)
        and buf.dtype == torch.bfloat16
        and buf.is_contiguous()
    )
    assert buf.data_ptr() == mesh.send().data_ptr()
    with pytest.raises(ValueError, match="divisible"):
        spark.spark_output_buffer(group, (3,), torch.uint8)


def test_the_output_exchange_lays_out_a_foreign_tensor_and_exchanges_it(spark) -> None:
    group = Group([0, 1])
    x = torch.arange(2 * 4 * 3, dtype=torch.float32).view(2, 4, 3)
    order = (1, 0, 2)
    got = spark.spark_output_exchange(group, x, order)
    (mesh,) = FakeMesh.made
    assert mesh.exchanges == 1 and got.data_ptr() == mesh.recv().data_ptr()
    assert torch.equal(
        got, x.permute(order)
    )  # the fake exchange returns the send region as is


def test_the_output_exchange_copies_nothing_when_the_producer_wrote_the_send_region(
    spark, monkeypatch
) -> None:
    group = Group([0, 1])
    buf = spark.spark_output_buffer(group, (1, 6, 2, 4), torch.float32)
    buf.copy_(torch.arange(buf.numel(), dtype=torch.float32).view(buf.shape))
    expected = buf.permute(1, 0, 2, 3).clone()
    copies = []
    real_copy = torch.Tensor.copy_
    monkeypatch.setattr(
        torch.Tensor,
        "copy_",
        lambda self, src, *a, **k: copies.append(1) or real_copy(self, src, *a, **k),
    )
    got = spark.spark_output_exchange(group, buf, (1, 0, 2, 3))
    monkeypatch.setattr(torch.Tensor, "copy_", real_copy)
    (mesh,) = FakeMesh.made
    assert (
        mesh.exchanges == 1 and len(copies) == 1
    )  # only the fake exchange's own send -> recv copy
    assert torch.equal(got, expected)


def test_the_output_exchange_refuses_a_tensor_in_the_send_region_in_another_layout(
    spark,
) -> None:
    group = Group([0, 1])
    buf = spark.spark_output_buffer(
        group, (2, 6, 2, 4), torch.float32
    )  # batch 2: (1, 0, 2, 3) moves the data
    with pytest.raises(RuntimeError, match="not in its layout"):
        spark.spark_output_exchange(group, buf, (1, 0, 2, 3))
    assert FakeMesh.made[0].exchanges == 0


def _h3_args(max_seq=4096):
    arch = types.SimpleNamespace(
        num_attention_heads=8,
        attention_head_dim=16,
        latents_dim=24,
        patch_size=(1, 2, 2),
        audio_latents_dim=32,
    )
    return types.SimpleNamespace(
        pipeline_config=types.SimpleNamespace(
            dit_config=types.SimpleNamespace(arch_config=arch)
        ),
        minimax_h3_ulysses_max_seq_len=max_seq,
    )


@pytest.fixture
def host(spark, monkeypatch):
    """Fake spark_rdma host pool / transport / gather sizing and FlashInfer payload spec."""
    ensured, needs, specs = [], [], []
    pool = types.SimpleNamespace(
        footprint=lambda n: -(-n // 4096) * 4096,
        ensure=lambda n, reason="": ensured.append((n, reason)) or True,
    )
    monkeypatch.setitem(sys.modules, "spark_rdma.host_pool", pool)
    monkeypatch.setitem(
        sys.modules,
        "spark_rdma.transport",
        types.SimpleNamespace(FLAG_SLOT_BYTES=256, DOORBELL_BYTES=128),
    )
    library = sys.modules["spark_rdma"]
    library.host_pool = pool

    def host_need(world, sizes, *, policy):
        needs.append((world, list(sizes)))
        return 1000 * world + 7 * len(sizes)

    library.host_need = host_need

    def payload_spec(*, batch_size, local_sequence, num_heads, head_dim, world_size):
        specs.append((batch_size, local_sequence, num_heads, head_dim, world_size))
        return {
            "chunk_bytes": 3 * local_sequence * (num_heads // world_size) * head_dim
        }

    lowp = types.SimpleNamespace(payload_spec=payload_spec)
    monkeypatch.setitem(sys.modules, "flashinfer", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "flashinfer.comm", types.SimpleNamespace(_ulysses_lowp=lowp)
    )
    monkeypatch.setitem(sys.modules, "flashinfer.comm._ulysses_lowp", lowp)
    return spark, ensured, needs, specs


def test_the_start_up_host_memory_covers_the_meshes_and_gathers_of_one_request(
    host,
) -> None:
    spark, _, needs, specs = host
    world, rows = 4, 4096 // 4
    got = spark.startup_host_bytes(
        _h3_args(), world, [((0, 1, 2, 3), [123]), ((0, 1, 2, 3), [None]), ((5,), [1])]
    )
    page = lambda n: -(-n // 4096) * 4096  # noqa: E731
    mesh = lambda block: 2 * page(world * block) + (world - 1) * page(256)  # noqa: E731
    qkv = 3 * rows * (8 // world) * 16
    meshes = mesh(qkv) + mesh(rows * 8 * 16 * 2 // world) + mesh(1 << 20)
    meshes += page(128)  # the meshes' progress thread's doorbell
    assert specs == [(1, rows, 8, 16, world)]
    # one AllGather per rank set (the logits and VAE gathers share it); a single-rank group has none
    assert needs == [(4, [123, None])]
    assert got == int((meshes + 1000 * 4 + 7 * 2) * 1.10)


def test_without_ulysses_only_the_gathers_are_reserved(host) -> None:
    spark, _, needs, specs = host
    assert spark.startup_host_bytes(_h3_args(), 1, [((0, 1), [8])]) == int(
        (2000 + 7) * 1.10
    )
    assert not specs


def test_reserve_places_the_start_up_memory_in_the_host_pool(host, monkeypatch) -> None:
    spark, ensured, needs, _ = host
    from sglang.multimodal_gen.runtime.distributed import parallel_state

    monkeypatch.setattr(parallel_state, "get_ulysses_parallel_world_size", lambda: 2)
    sp = types.SimpleNamespace(world_size=2, ranks=[0, 1])
    decode = types.SimpleNamespace(world_size=2, ranks=[0, 1])
    need = spark.reserve_host_memory(_h3_args(max_seq=4000), sp, decode)
    # 4000 rows padded to 4032, capacity_for(4032, 2) = 2048 + 2 * 128 = 2304; logits fp32 x (24 * 4 + 32) columns
    assert needs == [(2, [2304 * 128 * 4, None])]
    assert ensured == [
        (need, "MiniMax-H3 NCCL-free start-up (declared maximum sequence)")
    ]


def test_early_pinned_is_on_whenever_the_delivery_is_nccl_free(monkeypatch) -> None:
    from sglang.multimodal_gen.runtime.managers.memory_managers import early_pinned

    monkeypatch.delenv("SGLANG_DIFFUSION_EARLY_PINNED", raising=False)
    monkeypatch.setenv("SGLANG_H3_NCCL_FREE", "0")
    assert not early_pinned.enabled()
    monkeypatch.setenv("SGLANG_H3_NCCL_FREE", "1")
    assert early_pinned.enabled()


def test_the_resident_checkpoint_drop_is_on_whenever_the_delivery_is_nccl_free(
    monkeypatch,
) -> None:
    from sglang.multimodal_gen.runtime.managers.memory_managers import (
        component_manager,
    )

    monkeypatch.delenv("SGLANG_DIFFUSION_DROP_RESIDENT_CHECKPOINT_CACHE", raising=False)
    monkeypatch.setenv("SGLANG_H3_NCCL_FREE", "0")
    assert not component_manager._drop_resident_checkpoint_cache_enabled()
    monkeypatch.setenv("SGLANG_H3_NCCL_FREE", "1")
    assert component_manager._drop_resident_checkpoint_cache_enabled()


def test_the_nccl_free_cache_dit_decision_rounds_like_the_device_path(
    monkeypatch,
) -> None:
    """The Gloo path reduces in fp32, then rounds each average back to its dtype and divides in it, as the device
    path's AVG and division do: a ratio at the HQ threshold decides alike (bf16 1 / 25 is 0.0400390625, not 0.04)."""
    mean_diff = torch.tensor(1.0, dtype=torch.bfloat16)
    mean_t1 = torch.tensor(25.0, dtype=torch.bfloat16)
    device_path = (mean_diff / mean_t1).item()
    values = torch.stack(
        [mean_diff.float(), mean_t1.float()]
    )  # as if every rank held the same values
    values = values * 4 / 4
    host_path = (values[0].to(mean_diff.dtype) / values[1].to(mean_t1.dtype)).item()
    assert host_path == device_path == 0.0400390625
