"""Tests for separate NVLink (intra-node) and RDMA (inter-node) multi-node acquisition."""

from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path

import pytest
import yaml

from profiler import hardware_multinode as mn
from profiler import hardware_multinode_links as mn_links
from profiler.core import hardware_multinode as core_hw
from serving.core.config_builder import _create_network_config


def _synthetic_samples(
    npus: int,
    local_mem_bw_gbps: float,
    bw_by_coll: dict[str, float],
    lat_by_coll: dict[str, int],
) -> list[dict]:
    """Generate exact ASTRA-Sim Ring timings (us) for synthetic NVLink / RDMA tiers."""
    samples = []
    for nbytes in core_hw._SIZES_BYTES:
        for coll in core_hw._COLLECTIVES:
            terms = core_hw._ring_terms(coll, nbytes, npus, local_mem_bw_gbps)
            bw = bw_by_coll[coll]
            lat = lat_by_coll[coll]
            ns = terms["phases"] * (lat + terms["chunk_bytes"] * 1e9 / (bw * (1 << 30))) + terms["fixed_ns"]
            us = round(ns / 1e3, 4)
            samples.append(
                {
                    "collective": coll,
                    "bytes": nbytes,
                    "us": us,
                    "us_graphed": us,
                    "us_isolated": round(us + 3.0, 4),
                    "us_isolated_min": round(us + 2.5, 4),
                    "n": 100,
                }
            )
    return samples


def _sample_spec() -> dict:
    return {
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "compute_capability": "9.0",
        "sm_count": 132,
        "memory_total_gib": 80.0,
        "memory_bus_width_bit": 5120,
        "memory_clock_mhz": 2619,
        "memory_bw_gbps": 3350.0,
        "l2_cache_mib": 50.0,
        "sm_clock_mhz": 1980,
        "torch": "2.6.0",
        "cuda": "12.4",
    }


def test_resolve_tiers_layouts():
    selected, plan, unavailable = mn._resolve_tiers(None, world=4, local_world=2)
    assert selected == ["nvlink", "rdma"]
    assert plan["nvlink"]["ranks"] == [0, 1]
    assert plan["nvlink"]["npus"] == 2
    assert plan["rdma"]["ranks"] == [0, 2]
    assert plan["rdma"]["npus"] == 2
    assert unavailable == {}

    selected, plan, unavailable = mn._resolve_tiers(None, world=32, local_world=8)
    assert selected == ["nvlink", "rdma"]
    assert plan["nvlink"]["ranks"] == list(range(8))
    assert plan["nvlink"]["npus"] == 8
    assert plan["rdma"]["ranks"] == [0, 8, 16, 24]
    assert plan["rdma"]["npus"] == 4
    assert unavailable == {}

    selected, plan, unavailable = mn._resolve_tiers(None, world=2, local_world=1)
    assert selected == ["rdma"]
    assert plan["rdma"]["ranks"] == [0, 1]
    assert "nvlink" in unavailable

    selected, plan, unavailable = mn._resolve_tiers(None, world=4, local_world=4)
    assert selected == ["nvlink"]
    assert plan["nvlink"]["ranks"] == [0, 1, 2, 3]
    assert "rdma" in unavailable

    selected, plan, _ = mn._resolve_tiers(["nvlink", "rdma", "global"], world=4, local_world=2)
    assert selected == ["nvlink", "rdma", "global"]
    assert plan["global"]["ranks"] == [0, 1, 2, 3]

    with pytest.raises(ValueError, match="nvlink"):
        mn._resolve_tiers(["nvlink"], world=2, local_world=1)
    with pytest.raises(ValueError, match="rdma"):
        mn._resolve_tiers(["rdma"], world=4, local_world=4)


def test_separate_nvlink_and_rdma_fits_and_config_builder(tmp_path: Path):
    spec = _sample_spec()
    mem_bw = int(spec["memory_bw_gbps"])

    nv_samples = _synthetic_samples(
        npus=2,
        local_mem_bw_gbps=mem_bw,
        bw_by_coll={"all_reduce": 360.0, "all_gather": 340.0, "reduce_scatter": 320.0},
        lat_by_coll={"all_reduce": 2500, "all_gather": 2500, "reduce_scatter": 2500},
    )
    rd_samples = _synthetic_samples(
        npus=2,
        local_mem_bw_gbps=mem_bw,
        bw_by_coll={"all_reduce": 28.0, "all_gather": 24.0, "reduce_scatter": 22.0},
        lat_by_coll={"all_reduce": 14000, "all_gather": 14000, "reduce_scatter": 14000},
    )

    nv_fit = core_hw._fit(nv_samples, npus=2, local_mem_bw_gbps=mem_bw)
    rd_fit = core_hw._fit(rd_samples, npus=2, local_mem_bw_gbps=mem_bw)
    nv_record = {
        "tier": "nvlink",
        "link_class": "nvlink",
        "npus": 2,
        "ranks": [0, 1],
        "collectives": list(core_hw._COLLECTIVES),
        "dtype": "bfloat16",
        "samples": nv_samples,
        "fit": nv_fit,
        "collective_fits": core_hw._fit_collectives(
            nv_samples, npus=2, local_mem_bw_gbps=mem_bw, fixed_latency_ns=nv_fit["latency_ns"]
        ),
    }
    rd_record = {
        "tier": "rdma",
        "link_class": "rdma",
        "npus": 2,
        "ranks": [0, 2],
        "collectives": list(core_hw._COLLECTIVES),
        "dtype": "bfloat16",
        "samples": rd_samples,
        "fit": rd_fit,
        "collective_fits": core_hw._fit_collectives(
            rd_samples, npus=2, local_mem_bw_gbps=mem_bw, fixed_latency_ns=rd_fit["latency_ns"]
        ),
    }

    hw_path = tmp_path / "hardware.yaml"
    _, doc = core_hw.write_tiered_hardware_yaml(
        hw_path, "H100_2x2", spec, {"nvlink": nv_record, "rdma": rd_record}
    )

    assert doc["defaults"]["link_bw"]["dims"] == ["nvlink", "rdma"]
    nv_bw, rd_bw = doc["defaults"]["link_bw"]["value"]
    nv_lat, rd_lat = doc["defaults"]["link_latency"]["value"]
    assert 310.0 < nv_bw < 370.0
    assert 21.0 < rd_bw < 29.0
    assert abs(nv_lat - 2500) < 200
    assert abs(rd_lat - 14000) < 400

    # Per-collective fits recover each tier's true operation bandwidths closely
    ar_nv, ar_rd = doc["defaults"]["collective_links"]["all_reduce"]["link_bw"]["value"]
    ag_nv, ag_rd = doc["defaults"]["collective_links"]["all_gather"]["link_bw"]["value"]
    rs_nv, rs_rd = doc["defaults"]["collective_links"]["reduce_scatter"]["link_bw"]["value"]
    assert abs(ar_nv - 360.0) < 3.0
    assert abs(ag_nv - 340.0) < 3.0
    assert abs(rs_nv - 320.0) < 3.0
    assert abs(ar_rd - 28.0) < 0.5
    assert abs(ag_rd - 24.0) < 0.5
    assert abs(rs_rd - 22.0) < 0.5

    # Ready-to-merge cluster_links works directly in ASTRA-Sim 2-D [tp=2, dp=2] config builder
    links = core_hw.cluster_links_from_defaults(doc["defaults"])
    instances = [
        {"tp_size": 2, "pp_size": 1, "dp_group": "dp0", "num_npus": 2, "pd_type": None},
        {"tp_size": 2, "pp_size": 1, "dp_group": "dp0", "num_npus": 2, "pd_type": None},
    ]
    net_path = tmp_path / "network" / "network.yml"
    net_path.parent.mkdir(parents=True)
    _create_network_config(
        str(net_path),
        instances,
        links["link_bw"],
        links["link_latency"],
        collective_links=links["collective_links"],
    )
    net_yml = yaml.safe_load(net_path.read_text())
    assert net_yml["npus_count"] == [2, 2]
    assert net_yml["bandwidth"] == [pytest.approx(nv_bw), pytest.approx(rd_bw)]
    assert net_yml["latency"] == [pytest.approx(nv_lat), pytest.approx(rd_lat)]
    assert set(net_yml["collective_networks"]) == {"all_reduce", "all_gather", "reduce_scatter"}

    # hardware_defaults.apply_hardware_defaults can inherit the 2-D tiered hardware.yaml
    from serving.core import hardware_defaults as hd

    hd._cache["H100_2x2_TEST"] = doc
    try:
        cfg = {
            "num_nodes": 2,
            "nodes": [
                {"num_instances": 1, "instances": [{"hardware": "H100_2x2_TEST", "tp_size": 2, "dp_group": "dp0"}]},
                {"num_instances": 1, "instances": [{"hardware": "H100_2x2_TEST", "tp_size": 2, "dp_group": "dp0"}]},
            ],
        }
        hd.apply_hardware_defaults(cfg)
        assert cfg["link_bw"] == [nv_bw, rd_bw]
        assert cfg["link_latency"] == [nv_lat, rd_lat]
        assert cfg["collective_links"]["all_reduce"]["link_bw"] == [ar_nv, ar_rd]
    finally:
        hd._cache.pop("H100_2x2_TEST", None)

    # Offline independent-latency fitter supports both tiered and standalone hardware.yaml
    out_links = tmp_path / "offline_links"
    assert mn_links.main(["--hardware-yaml", str(hw_path), "--output-dir", str(out_links)]) == 0
    derived = json.loads((out_links / "cluster_links.json").read_text())
    assert len(derived["link_bw"]) == 2
    assert len(derived["collective_links"]["all_reduce"]["link_latency"]) == 2
    assert (out_links / "nvlink" / "cluster_links.json").exists()
    assert (out_links / "rdma" / "cluster_links.json").exists()

    # Legacy single-tier hardware.yaml still works
    nv_only_yaml = tmp_path / "nv_only.yaml"
    core_hw.write_hardware_yaml(nv_only_yaml, "H100_nv", spec, nv_record)
    out_nv = tmp_path / "offline_nv"
    assert mn_links.main(["--hardware-yaml", str(nv_only_yaml), "--output-dir", str(out_nv)]) == 0
    derived_nv = json.loads((out_nv / "cluster_links.json").read_text())
    assert isinstance(derived_nv["link_bw"], float)
    assert isinstance(derived_nv["collective_links"]["all_reduce"]["link_latency"], int)


def test_multinode_main_orchestrates_nvlink_and_rdma_separately(tmp_path: Path, monkeypatch):
    """Simulate a 2-node x 2-GPU torchrun job to verify barrier/tier orchestration."""
    world = 4
    local_world = 2
    spec = _sample_spec()
    mem_bw = int(spec["memory_bw_gbps"])

    nv_samples = _synthetic_samples(
        npus=2,
        local_mem_bw_gbps=mem_bw,
        bw_by_coll={"all_reduce": 350.0, "all_gather": 330.0, "reduce_scatter": 310.0},
        lat_by_coll={"all_reduce": 2200, "all_gather": 2200, "reduce_scatter": 2200},
    )
    rd_samples = _synthetic_samples(
        npus=2,
        local_mem_bw_gbps=mem_bw,
        bw_by_coll={"all_reduce": 26.0, "all_gather": 23.0, "reduce_scatter": 21.0},
        lat_by_coll={"all_reduce": 12000, "all_gather": 12000, "reduce_scatter": 12000},
    )

    class _FakePrefixStore:
        def __init__(self, prefix: str, base):
            self.prefix = prefix
            self.base = base

        @property
        def full_prefix(self) -> str:
            if isinstance(self.base, _FakePrefixStore):
                return self.base.full_prefix + self.prefix
            return self.prefix

    class _FakeTCPStore:
        def __init__(self, host, port, is_master=False, timeout=None):
            self.host = host
            self.port = port

    # Per-group synchronization keyed by store prefix
    lock = threading.Lock()
    groups: dict[str, dict] = {}
    tls = threading.local()
    worker_calls: list[tuple[str, int, int, int]] = []

    def _get_group(key: str, size: int) -> dict:
        with lock:
            g = groups.get(key)
            if g is None:
                g = {
                    "barrier": threading.Barrier(size, timeout=10),
                    "gathered": [None] * size,
                }
                groups[key] = g
            return g

    fake_dist = types.ModuleType("torch.distributed")
    fake_dist.PrefixStore = _FakePrefixStore
    fake_dist.TCPStore = _FakeTCPStore

    def _init_pg(backend, rank, world_size, store=None, timeout=None):
        assert not getattr(tls, "inited", False), "Previous process group was not destroyed"
        key = store.full_prefix if store is not None else f"default_{backend}_{world_size}"
        tls.inited = True
        tls.pg_key = key
        tls.rank = rank
        tls.world = world_size
        _get_group(key, world_size)

    def _barrier():
        g = _get_group(tls.pg_key, tls.world)
        g["barrier"].wait()

    def _all_gather_object(out_list, obj):
        g = _get_group(tls.pg_key, tls.world)
        g["gathered"][tls.rank] = obj
        g["barrier"].wait()
        for i in range(tls.world):
            out_list[i] = g["gathered"][i]
        g["barrier"].wait()

    def _destroy_pg():
        tls.inited = False
        tls.pg_key = None

    def _is_initialized():
        return bool(getattr(tls, "inited", False))

    fake_dist.init_process_group = _init_pg
    fake_dist.barrier = _barrier
    fake_dist.all_gather_object = _all_gather_object
    fake_dist.destroy_process_group = _destroy_pg
    fake_dist.is_initialized = _is_initialized

    fake_cuda = types.SimpleNamespace(
        device_count=lambda: local_world,
        set_device=lambda idx: None,
        get_device_properties=lambda idx: types.SimpleNamespace(
            name=spec["gpu_name"], uuid=f"GPU-mock-{idx}"
        ),
        nccl=types.SimpleNamespace(version=lambda: (2, 26, 2)),
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.__version__ = "2.6.0"
    fake_torch.version = types.SimpleNamespace(cuda="12.4")
    fake_torch.cuda = fake_cuda
    fake_torch.distributed = fake_dist

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)
    monkeypatch.setattr(core_hw, "probe_spec", lambda: dict(spec))

    def _fake_worker(rank, sub_world, sizes, out_path, local_rank=None, store=None):
        prefix = store.full_prefix
        with lock:
            worker_calls.append((prefix, rank, sub_world, local_rank))
        g = _get_group(f"worker:{prefix}", sub_world)
        g["barrier"].wait()
        if rank != 0:
            return []
        if "tier_nvlink/" in prefix:
            return list(nv_samples)
        if "tier_rdma/" in prefix:
            return list(rd_samples)
        raise AssertionError(f"Unexpected prefix: {prefix}")

    monkeypatch.setattr(core_hw, "_worker", _fake_worker)

    # Isolate per-thread environment layout
    def _thread_layout(npus):
        assert npus == world
        return tls.env_rank, tls.env_local, world, local_world

    monkeypatch.setattr(mn, "_layout", _thread_layout)
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29599")

    out_dir = tmp_path / "run_2x2"
    errors = []

    def _run_rank(r: int):
        tls.env_rank = r
        tls.env_local = r % local_world
        try:
            rc = mn.main(
                [
                    "--hardware", "H100_2x2",
                    "--npus", str(world),
                    "--repeats", "2",
                    "--output-dir", str(out_dir),
                ]
            )
            assert rc == 0
        except BaseException as exc:  # noqa: BLE001
            errors.append((r, exc))

    threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive()

    assert errors == []

    # Verify exact rank participation: nvlink=[0,1] (local 0,1), rdma=[0,2] (local 0,0)
    nv_calls = [(r, sw, lr) for p, r, sw, lr in worker_calls if "tier_nvlink/" in p]
    rd_calls = [(r, sw, lr) for p, r, sw, lr in worker_calls if "tier_rdma/" in p]
    assert len(nv_calls) == 2 * 2  # 2 repeats x 2 ranks
    assert len(rd_calls) == 2 * 2  # 2 repeats x 2 ranks
    assert {(r, lr) for r, _, lr in nv_calls} == {(0, 0), (1, 1)}
    assert {(r, lr) for r, _, lr in rd_calls} == {(0, 0), (1, 0)}

    # Verify generated outputs
    completed = json.loads((out_dir / "COMPLETED.json").read_text())
    assert completed["status"] == "completed"
    assert completed["tiers"] == ["nvlink", "rdma"]
    assert set(completed["samples_by_tier"]) == {"nvlink", "rdma"}

    assert (out_dir / "nvlink" / "hardware.yaml").exists()
    assert (out_dir / "nvlink" / "cluster_links.json").exists()
    assert (out_dir / "rdma" / "hardware.yaml").exists()
    assert (out_dir / "rdma" / "cluster_links.json").exists()

    top_links = json.loads((out_dir / "cluster_links.json").read_text())
    nv_links = json.loads((out_dir / "nvlink" / "cluster_links.json").read_text())
    rd_links = json.loads((out_dir / "rdma" / "cluster_links.json").read_text())
    assert top_links["link_bw"] == [nv_links["link_bw"], rd_links["link_bw"]]
    assert top_links["link_latency"] == [nv_links["link_latency"], rd_links["link_latency"]]
    assert nv_links["link_bw"] > 300.0
    assert rd_links["link_bw"] < 30.0
    assert nv_links["link_latency"] < rd_links["link_latency"]
