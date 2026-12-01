"""Automated tests for LLMServingSim WebUI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from serving.core.config_error import ConfigError
from webui.comm_timeline import build_comm_timeline
from webui.command import build_serving_argv, format_command_preview
from webui.defaults import build_default_16gpu_2node_spec
from webui.meta import (
    export_cli_metadata,
    list_clusters,
    list_hardware,
    list_models,
    list_workloads,
)
from webui.results import resolve_safe_run_file, summarize_run_csv
from webui.runner import RunManager
from webui.validate import validate_spec

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestWebuiMetaAndCatalog(unittest.TestCase):
    def test_cli_metadata_introspection(self):
        meta = export_cli_metadata()
        dests = {f["dest"]: f for f in meta["flags"]}
        self.assertIn("max_num_seqs", dests)
        self.assertIn("async_scheduling", dests)
        self.assertEqual(dests["async_scheduling"]["kind"], "bool_optional")
        self.assertIn("network_backend", dests)
        self.assertEqual(dests["network_backend"]["choices"], ["analytical", "ns3"])
        self.assertIn("validate_only", dests)

    def test_all_cluster_templates_roundtrip(self):
        clusters = list_clusters(REPO_ROOT)
        self.assertEqual(len(clusters), 7)
        for entry in clusters:
            path = REPO_ROOT / entry["path"]
            raw = json.loads(path.read_text(encoding="utf-8"))
            rt = json.loads(json.dumps(raw))
            self.assertEqual(raw, rt)

    def test_catalogs_non_empty(self):
        self.assertGreater(len(list_models(REPO_ROOT)), 0)
        self.assertGreater(len(list_hardware(REPO_ROOT)), 0)
        self.assertGreater(len(list_workloads(REPO_ROOT)), 0)


class TestWebuiValidation(unittest.TestCase):
    def _base_spec(self):
        cfg = json.loads(
            (REPO_ROOT / "configs/cluster/single_node_single_instance.json").read_text(encoding="utf-8")
        )
        return {
            "spec_version": 1,
            "name": "test-run",
            "cluster": cfg,
            "fault": {"mode": "none", "path": None, "config": None},
            "cli": {"network_backend": "analytical"},
            "workload": {"dataset": "", "num_reqs": 0},
            "monitor": {"enabled": False},
        }

    def test_valid_baseline_config(self):
        res = validate_spec(self._base_spec(), REPO_ROOT)
        self.assertTrue(res["ok"], res["errors"])

    def test_pp_exceeds_hidden_layers(self):
        spec = self._base_spec()
        inst = spec["cluster"]["nodes"][0]["instances"][0]
        inst["pp_size"] = 999
        inst["num_npus"] = inst["tp_size"] * 999
        res = validate_spec(spec, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertTrue(any("/pp_size" in e["path"] for e in res["errors"]))

    def test_invalid_cc_mode(self):
        spec = self._base_spec()
        spec["cli"]["network_backend"] = "ns3"
        spec["cluster"]["ns3"] = {"config": {"CC_MODE": 2}}
        res = validate_spec(spec, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertTrue(any("CC_MODE" in e["path"] for e in res["errors"]))

    def test_host_dispatch_latency_warns_with_async_scheduling(self):
        spec = self._base_spec()
        spec["cli"]["network_backend"] = "ns3"
        spec["cli"]["async_scheduling"] = True
        spec["cluster"]["ns3"] = {"host_dispatch_latency_ns": 500}
        res = validate_spec(spec, REPO_ROOT)
        self.assertTrue(any("host_dispatch_latency_ns" in w for w in res["warnings"]))

    def test_overlapping_fault_rules_rejected(self):
        spec = self._base_spec()
        spec["cli"]["network_backend"] = "ns3"
        spec["fault"] = {
            "mode": "inline",
            "config": {
                "enabled": True,
                "faults": [
                    {
                        "id": "f1",
                        "target": {"link": [0, 1], "direction": "both"},
                        "effect": {"type": "bandwidth", "bandwidth_gbps": 100},
                        "schedule": {"mode": "window", "start_ns": 0, "duration_ns": 1000},
                    },
                    {
                        "id": "f2",
                        "target": {"link": [1, 0], "direction": "forward"},
                        "effect": {"type": "bandwidth", "bandwidth_gbps": 50},
                        "schedule": {"mode": "window", "start_ns": 500, "duration_ns": 1000},
                    },
                ],
            },
        }
        res = validate_spec(spec, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertTrue(any("重叠" in e["msg"] or "overlaps" in e["msg"] for e in res["errors"]))

    def test_default_16gpu_2node_nvlink_rdma_preset(self):
        spec = build_default_16gpu_2node_spec()
        self.assertEqual(spec["cluster"]["num_nodes"], 2)
        total_npus = sum(
            inst["num_npus"]
            for node in spec["cluster"]["nodes"]
            for inst in node["instances"]
        )
        self.assertEqual(total_npus, 16)
        link_classes = {lk["link_class"] for lk in spec["cluster"]["ns3"]["links"]}
        self.assertEqual(link_classes, {"nvlink", "rdma"})

        res_off = validate_spec(spec, REPO_ROOT)
        self.assertTrue(res_off["ok"], res_off["errors"])

        spec["fault"]["mode"] = "inline"
        spec["fault"]["config"]["enabled"] = True
        res_on = validate_spec(spec, REPO_ROOT)
        self.assertTrue(res_on["ok"], res_on["errors"])

    def test_config_error_is_value_error(self):
        err = ConfigError("bad field", path="/ns3/pxn")
        self.assertIsInstance(err, ValueError)
        self.assertEqual(err.path, "/ns3/pxn")


class TestWebuiCommandAndResults(unittest.TestCase):
    def test_command_preview_and_bool_optional(self):
        spec = {
            "cluster_ref": "configs/cluster/h100_llama8b.json",
            "cli": {
                "network_backend": "ns3",
                "max_num_seqs": 64,
                "enable_prefix_caching": False,
            },
            "workload": {"dataset": "workloads/example_trace.jsonl", "num_reqs": 10},
            "monitor": {"enabled": True, "max_rss_gib": 32, "min_available_gib": 8},
        }
        argv = build_serving_argv(spec, wrap_monitor=True, monitor_output="outputs/res.csv")
        self.assertIn("scripts/monitor_run.py", argv)
        self.assertIn("--no-enable-prefix-caching", argv)
        self.assertIn("--network-backend", argv)
        self.assertIn("ns3", argv)
        preview = format_command_preview(spec)
        self.assertIn("#!/usr/bin/env bash", preview["run_sh"])

    def test_csv_summary_and_safe_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            csv_file = tdir / "output.csv"
            csv_file.write_text(
                "request_id,ttft_ms,tpot_ms\n1,10.0,2.0\n2,20.0,4.0\n3,30.0,6.0\n",
                encoding="utf-8",
            )
            summary = summarize_run_csv(csv_file)
            self.assertEqual(summary["num_requests"], 3)
            self.assertAlmostEqual(summary["metrics"]["ttft_ms"]["p50"], 20.0)
            self.assertIsNotNone(resolve_safe_run_file(tdir, "output.csv"))
            self.assertIsNone(resolve_safe_run_file(tdir, "../etc/passwd"))

    def test_run_manager_defaults_and_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = RunManager(REPO_ROOT, Path(tmp), max_concurrent=8)
            try:
                self.assertEqual(mgr.max_concurrent, 8)
                self.assertEqual(mgr.set_max_concurrent(4), 4)
                self.assertEqual(mgr.max_concurrent, 4)
            finally:
                mgr.shutdown()

    def test_comm_timeline_aggregation_and_faults(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_1"
            ns3_dir = Path(tmp) / "ns3"
            out_dir = ns3_dir / "output"
            run_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)

            # Unavailable before outputs exist
            empty_res = build_comm_timeline(run_dir, ns3_dir)
            self.assertFalse(empty_res["available"])

            (run_dir / "cluster.json").write_text(json.dumps({
                "num_nodes": 2,
                "nodes": [
                    {"num_instances": 1, "instances": [{"num_npus": 2, "tp_size": 2, "pp_size": 1}]},
                    {"num_instances": 1, "instances": [{"num_npus": 2, "tp_size": 2, "pp_size": 1}]},
                ],
            }), encoding="utf-8")

            (ns3_dir / "network_manifest.json").write_text(json.dumps({
                "npu_endpoints": 4,
                "switches": [4, 5, 6],
                "links": [
                    {"src": 0, "dst": 4, "bandwidth_bps": 3600e9, "latency_ns": 250, "link_class": "nvlink"},
                    {"src": 1, "dst": 4, "bandwidth_bps": 3600e9, "latency_ns": 250, "link_class": "nvlink"},
                    {"src": 0, "dst": 6, "bandwidth_bps": 200e9, "latency_ns": 500, "link_class": "rdma"},
                    {"src": 2, "dst": 6, "bandwidth_bps": 200e9, "latency_ns": 500, "link_class": "rdma"},
                ],
            }), encoding="utf-8")

            (out_dir / "routes.txt").write_text(
                "0 1 nvlink 4\n"
                "0 2 rdma 6\n"
                "switch 4 nvlink dst 1 nexthops 1\n"
                "switch 6 rdma dst 2 nexthops 2\n",
                encoding="utf-8",
            )
            (out_dir / "port_bandwidth.csv").write_text(
                "time_ns,node_id,port_id,peer_node_id,link_bandwidth_bps,interval_ns,tx_bytes,rx_bytes,tx_gbps,rx_gbps\n"
                "1000000,0,1,4,3600000000000,1000000,12500000,0,100.0,0.0\n"
                "2000000,0,2,6,200000000000,1000000,25000000,0,200.0,0.0\n",
                encoding="utf-8",
            )
            (out_dir / "fct.txt").write_text(
                "0b000001 0b000101 10000 100 163840 500000 1200 1200\n"
                "0b000001 0b000201 10001 100 327680 1500000 6000 2000\n",
                encoding="utf-8",
            )
            (out_dir / "faults.csv").write_text(
                "time_ns,fault_id,action,kind,direction,src,dst,param1,param2\n"
                "1200000,f0,inject,blackhole,both,0,6,0,0\n"
                "1800000,f0,recover,blackhole,both,0,6,0,0\n",
                encoding="utf-8",
            )

            res = build_comm_timeline(run_dir, ns3_dir, bins=20)
            self.assertTrue(res["available"])
            self.assertEqual(res["summary"]["total_flows"], 2)
            self.assertIn("TP", res["summary"]["by_comm_type"])
            self.assertIn("DP / EP", res["summary"]["by_comm_type"])
            all_flows = [fl for fr in res["frames"] for fl in fr["flows"]]
            tp_flow = next(fl for fl in all_flows if fl["src"] == 0 and fl["dst"] == 1)
            dp_flow = next(fl for fl in all_flows if fl["src"] == 0 and fl["dst"] == 2)
            self.assertEqual(tp_flow["comm_type"], "TP")
            self.assertEqual(tp_flow["paths"], [[0, 4, 1]])
            self.assertEqual(dp_flow["comm_type"], "DP / EP")
            self.assertEqual(dp_flow["paths"], [[0, 6, 2]])
            self.assertAlmostEqual(dp_flow["max_slowdown"], 3.0)
            fault_frames = [fr for fr in res["frames"] if fr["active_faults"]]
            self.assertGreater(len(fault_frames), 0)
            self.assertEqual(fault_frames[0]["active_faults"][0]["fault_id"], "f0")


class TestWebuiFastApiSmoke(unittest.TestCase):
    def test_fastapi_endpoints_if_installed(self):
        try:
            from fastapi.testclient import TestClient
            from webui.server import create_app
        except ModuleNotFoundError:
            self.skipTest("fastapi not installed in host Python (runs inside sim container)")

        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(repo_root=REPO_ROOT, runs_root=Path(tmp), max_concurrent=8)
            with TestClient(app) as client:
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/api/defaults").status_code, 200)
                self.assertEqual(client.get("/api/meta/cli").status_code, 200)
                self.assertEqual(client.get("/api/settings").json()["max_concurrent"], 8)
                put = client.put("/api/settings", json={"max_concurrent": 4})
                self.assertEqual(put.json()["max_concurrent"], 4)
                save = client.post("/api/saved", json={"name": "draft1.json", "content": {"a": 1}})
                self.assertEqual(save.status_code, 200)
                self.assertEqual(client.get("/api/saved/draft1.json").json(), {"a": 1})


if __name__ == "__main__":
    unittest.main()
