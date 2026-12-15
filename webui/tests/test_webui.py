"""Automated tests for LLMServingSim WebUI."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from serving.core.config_error import ConfigError
from webui import comm_trace
from webui.comm_timeline import build_comm_timeline
from webui.comm_trace import (
    get_collective_detail,
    get_collective_frames,
    get_comm_trace_overview,
    get_flow_rate_series,
    get_snapshot_at,
    list_collectives,
)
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
from webui.validate import _localize_backend_error, validate_spec

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestWebuiMetaAndCatalog(unittest.TestCase):
    def test_cli_metadata_introspection(self):
        meta = export_cli_metadata()
        dests = {f["dest"]: f for f in meta["flags"]}
        self.assertIn("max_num_seqs", dests)
        self.assertIn("async_scheduling", dests)
        self.assertEqual(dests["async_scheduling"]["kind"], "bool_optional")
        self.assertIn("network_backend", dests)
        self.assertEqual(dests["network_backend"]["choices"], ["analytical", "analytical-ca", "ns3"])
        self.assertIn("ca_topology", dests)
        self.assertIn("analytical_topology", dests)
        self.assertIn("validate_only", dests)

    def test_all_cluster_templates_roundtrip(self):
        clusters = list_clusters(REPO_ROOT)
        self.assertEqual(len(clusters), 9)
        for entry in clusters:
            path = REPO_ROOT / entry["path"]
            raw = json.loads(path.read_text(encoding="utf-8"))
            rt = json.loads(json.dumps(raw))
            self.assertEqual(raw, rt)

    def test_catalogs_non_empty(self):
        self.assertGreater(len(list_models(REPO_ROOT)), 0)
        hws = list_hardware(REPO_ROOT)
        self.assertGreater(len(hws), 0)
        hw_by_name = {h["name"]: h for h in hws}
        if "H100" in hw_by_name:
            self.assertEqual(hw_by_name["H100"]["npu_mem"]["mem_size"], 80)
            self.assertEqual(hw_by_name["H100"]["npu_mem"]["mem_bw"], 3350.0)
            self.assertEqual(hw_by_name["H100"]["npu_mem"]["mem_latency"], 0)
        if "RTX4090" in hw_by_name:
            self.assertEqual(hw_by_name["RTX4090"]["npu_mem"]["mem_size"], 24)
            self.assertEqual(hw_by_name["RTX4090"]["npu_mem"]["mem_bw"], 1008)
        if "RTXPRO6000" in hw_by_name:
            self.assertEqual(hw_by_name["RTXPRO6000"]["npu_mem"]["mem_size"], 95)
            self.assertEqual(hw_by_name["RTXPRO6000"]["npu_mem"]["mem_bw"], 1597.6)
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
        inst0 = spec["cluster"]["nodes"][0]["instances"][0]
        self.assertEqual(inst0["hardware"], "RTXPRO6000")
        self.assertEqual(inst0["npu_mem"], {"mem_size": 95, "mem_bw": 1597.6, "mem_latency": 0})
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

    def test_validation_errors_are_localized_to_chinese(self):
        # Backend authoritative error: invalid switch numbering
        spec = self._base_spec()
        spec["cli"]["network_backend"] = "ns3"
        spec["cluster"]["ns3"] = {
            "switches": [99],
            "links": [{"src": 0, "dst": 99, "rate": 400, "latency": 0.5}],
        }
        res = validate_spec(spec, REPO_ROOT)
        self.assertFalse(res["ok"])
        self.assertTrue(any("交换机编号" in e["msg"] for e in res["errors"]), res["errors"])

        # Direct backend translator checks
        dim_msg = _localize_backend_error("Logical ns3 dimensions do not cover all NPUs")
        self.assertIn("逻辑维度", dim_msg)
        dp_msg = _localize_backend_error("DP group 'g0': tp_size mismatch (4 vs 8)")
        self.assertIn("DP 组 'g0'", dp_msg)
        self.assertIn("不一致", dp_msg)
        unk_msg = _localize_backend_error("Some unexpected backend error")
        self.assertTrue(unk_msg.startswith("配置校验失败："))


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

    def test_comm_trace_subgroup_separation_steps_and_paused_flows(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_ct"
            ns3_dir = Path(tmp) / "ns3"
            out_dir = ns3_dir / "output"
            run_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)

            self.assertFalse(get_comm_trace_overview(run_dir, ns3_dir)["available"])

            (run_dir / "cluster.json").write_text(json.dumps({
                "num_nodes": 2,
                "nodes": [
                    {"num_instances": 1, "instances": [{"num_npus": 2, "tp_size": 2, "pp_size": 1}]},
                    {"num_instances": 1, "instances": [{"num_npus": 2, "tp_size": 2, "pp_size": 1}]},
                ],
            }), encoding="utf-8")
            (ns3_dir / "network_manifest.json").write_text(json.dumps({
                "logical_dims": [2, 2],
                "npu_endpoints": 4,
                "switches": [4, 5, 6, 7, 8, 9],
                "links": [
                    {"src": 0, "dst": 4, "bandwidth_bps": 3600e9, "latency_ns": 250, "link_class": "nvlink"},
                    {"src": 1, "dst": 4, "bandwidth_bps": 3600e9, "latency_ns": 250, "link_class": "nvlink"},
                    {"src": 2, "dst": 5, "bandwidth_bps": 3600e9, "latency_ns": 250, "link_class": "nvlink"},
                    {"src": 3, "dst": 5, "bandwidth_bps": 3600e9, "latency_ns": 250, "link_class": "nvlink"},
                    {"src": 0, "dst": 6, "bandwidth_bps": 200e9, "latency_ns": 500, "link_class": "rdma"},
                    {"src": 2, "dst": 7, "bandwidth_bps": 200e9, "latency_ns": 500, "link_class": "rdma"},
                    {"src": 6, "dst": 8, "bandwidth_bps": 200e9, "latency_ns": 500, "link_class": "rdma"},
                    {"src": 6, "dst": 9, "bandwidth_bps": 200e9, "latency_ns": 500, "link_class": "rdma"},
                    {"src": 7, "dst": 8, "bandwidth_bps": 200e9, "latency_ns": 500, "link_class": "rdma"},
                    {"src": 7, "dst": 9, "bandwidth_bps": 200e9, "latency_ns": 500, "link_class": "rdma"},
                ],
            }), encoding="utf-8")

            # Two disjoint TP groups ({0,1} and {2,3}) both have group_seq=0, involved_mask=1!
            # Plus one cross-node EP collective ({0,2}, involved_mask=2) hitting fault on 7<->9 with reroute!
            (out_dir / "comm_collectives.csv").write_text(
                "rank,coll_kind,group_seq,involved_mask,dataset_id,workload_id,iteration,et_node_id,et_node_name,comm_type,algo,comm_size_bytes,num_chunks,start_ns,end_ns\n"
                "0,COLL,0,1,0,dp_A_batch0,1,10,COMM_COLL_NODE_o_proj_6_ALLREDUCE,ALL_REDUCE,Ring,327680,1,1000,4000\n"
                "1,COLL,0,1,1,dp_A_batch0,1,10,COMM_COLL_NODE_o_proj_6_ALLREDUCE,ALL_REDUCE,Ring,327680,1,1050,4050\n"
                "2,COLL,0,1,2,dp_A_batch0,1,10,COMM_COLL_NODE_o_proj_6_ALLREDUCE,ALL_REDUCE,Ring,327680,1,1100,4100\n"
                "3,COLL,0,1,3,dp_A_batch0,1,10,COMM_COLL_NODE_o_proj_6_ALLREDUCE,ALL_REDUCE,Ring,327680,1,1120,4120\n"
                "0,COLL,0,2,4,dp_A_batch0,1,20,COMM_COLL_NODE_expert_start_ALLGATHER,ALL_GATHER,Ring,163840,1,10000,20000\n"
                "2,COLL,0,2,5,dp_A_batch0,1,20,COMM_COLL_NODE_expert_start_ALLGATHER,ALL_GATHER,Ring,163840,1,10000,20000\n",
                encoding="utf-8",
            )
            (out_dir / "comm_messages.csv").write_text(
                "msg_id,rank,dataset_id,stream_id,chunk_idx,phase_idx,phase_op,step_idx,nccl_fid,src,dst,pxn_proxy,size_bytes,subflow_cnt,start_ns,end_ns,min_subflow_fct_ns,max_subflow_fct_ns,paths_summary\n"
                "1,0,0,500000001,0,0,REDUCE_SCATTER,0,-1,0,1,-1,163840,1,1010,2300,1290,1290,0>4>1*1\n"
                "2,0,0,500000001,0,1,ALL_GATHER,0,-1,0,1,-1,163840,1,2600,3900,1300,1300,0>4>1*1\n"
                "3,2,2,500000001,0,0,REDUCE_SCATTER,0,-1,2,3,-1,163840,1,1110,2400,1290,1290,2>5>3*1\n"
                "4,0,4,500000002,0,0,ALL_GATHER,0,-1,0,2,-1,163840,2,10100,19800,1500,9700,0>6>9>7>2*1;0>6>8>7>2*1\n",
                encoding="utf-8",
            )
            (out_dir / "comm_subflows.csv").write_text(
                "msg_id,leg,src,dst,sport,dport,size_bytes,start_ns,fct_ns,standalone_fct_ns,path_start,path_end\n"
                "1,0,0,1,10000,100,163840,1010,1290,1290,0>4>1,0>4>1\n"
                "2,0,0,1,10001,100,163840,2600,1300,1290,0>4>1,0>4>1\n"
                "3,0,2,3,10000,100,163840,1110,1290,1290,2>5>3,2>5>3\n"
                "4,0,0,2,10002,100,81920,10100,9700,1500,0>6>9>7>2,0>6>8>7>2\n"
                "4,0,0,2,10003,100,81920,10100,1500,1500,0>6>8>7>2,0>6>8>7>2\n",
                encoding="utf-8",
            )
            (out_dir / "faults.csv").write_text(
                "time_ns,fault_id,action,kind,direction,src,dst,param1,param2\n"
                "9000,f0,inject,blackhole,both,7,9,0,0\n"
                "25000,f0,recover,blackhole,both,7,9,0,0\n",
                encoding="utf-8",
            )
            (out_dir / "qp_rate.csv").write_text(
                "time_ns,src_node_id,dst_node_id,src_port,dst_port,size_bytes,rate_bps\n"
                "10100,0,2,10002,100,81920,200000000000\n"
                "15000,0,2,10002,100,81920,50000000000\n",
                encoding="utf-8",
            )

            ov = get_comm_trace_overview(run_dir, ns3_dir)
            self.assertTrue(ov["available"])
            # Must be 3 distinct collectives: TP {0,1}, TP {2,3}, DP/EP {0,2}!
            self.assertEqual(ov["total_collectives"], 3)
            self.assertEqual(ov["fault_affected_collectives"], 1)
            self.assertEqual(ov["rerouted_collectives"], 1)

            colls = list_collectives(run_dir, ns3_dir)["items"]
            self.assertEqual(colls[0]["ranks"], [0, 1])
            self.assertEqual(colls[1]["ranks"], [2, 3])
            self.assertEqual(colls[2]["ranks"], [0, 2])
            self.assertTrue(colls[2]["fault_affected"])
            self.assertTrue(colls[2]["rerouted"])

            # Check TP {0,1} phases (RS then AG)
            tp_det = get_collective_detail(run_dir, ns3_dir, colls[0]["coll_id"])
            self.assertEqual([p["phase_op"] for p in tp_det["phases"]], ["REDUCE_SCATTER", "ALL_GATHER"])

            # Check paused snapshot inside faulted EP collective (t = 12000: sport 10002 inflight, 10003 done!)
            snap = get_snapshot_at(run_dir, ns3_dir, 12000)
            self.assertTrue(snap["exact_match"])
            self.assertEqual(len(snap["collectives"]), 1)
            self.assertEqual(snap["collectives"][0]["coll_id"], colls[2]["coll_id"])
            self.assertEqual(len(snap["inflight_flows"]), 1)
            self.assertEqual(snap["inflight_flows"][0]["sport"], 10002)

            # Check flow rate curve slicing
            rates = get_flow_rate_series(ns3_dir, src=0, dst=2, sport=10002, start_ns=10100, end_ns=19800)
            self.assertEqual(len(rates), 2)
            self.assertAlmostEqual(rates[1]["rate_gbps"], 50.0)

            # Check batch playback frames API
            frames_res = get_collective_frames(run_dir, ns3_dir, limit=20)
            self.assertTrue(frames_res["available"])
            self.assertEqual(len(frames_res["frames"]), 3)
            self.assertTrue(frames_res["frames"][2]["fault_affected"])
            self.assertGreater(len(frames_res["frames"][2]["edges"]), 0)
            self.assertGreater(len(frames_res["frames"][2]["arrows"]), 0)

            # Requests should still read the previous snapshot while a rebuild is blocked.
            db_path = run_dir / "comm_trace.sqlite"
            rebuild_started = threading.Event()
            finish_rebuild = threading.Event()
            original_build = comm_trace._build_comm_trace_db

            def slow_build(*args):
                rebuild_started.set()
                if not finish_rebuild.wait(timeout=10):
                    raise TimeoutError("Test did not unblock the cache build")
                original_build(*args)

            with (out_dir / "comm_collectives.csv").open("a", encoding="utf-8") as trace:
                trace.write("\n")
            (run_dir / "status.json").write_text('{"status":"running"}', encoding="utf-8")
            snapshot_id = frames_res["snapshot_id"]
            with (
                patch.object(comm_trace, "_LIVE_REBUILD_COOLDOWN_S", 0),
                patch.object(comm_trace, "_build_comm_trace_db", side_effect=slow_build) as build,
            ):
                try:
                    stale_frames = get_collective_frames(run_dir, ns3_dir, limit=20)
                    self.assertTrue(rebuild_started.wait(timeout=5))
                    self.assertEqual(stale_frames["snapshot_id"], snapshot_id)
                    self.assertTrue(get_collective_detail(run_dir, ns3_dir, 1, snapshot_id=snapshot_id)["available"])
                    build.assert_called_once()
                finally:
                    finish_rebuild.set()
                    with comm_trace._get_build_lock(db_path):
                        pass

            current = get_collective_frames(run_dir, ns3_dir, limit=20)
            self.assertNotEqual(current["snapshot_id"], snapshot_id)
            self.assertTrue(get_collective_detail(run_dir, ns3_dir, 1, snapshot_id=snapshot_id)["snapshot_changed"])
            self.assertTrue(get_collective_detail(run_dir, ns3_dir, 1, snapshot_id=current["snapshot_id"])["available"])

            # Simulate the subflow CSV disappearing between the existence check and open.
            with (out_dir / "comm_collectives.csv").open("a", encoding="utf-8") as trace:
                trace.write("\n")
            flow_csv = out_dir / "comm_subflows.csv"

            def remove_subflows_then_build(*args):
                flow_csv.unlink()
                original_build(*args)

            with (
                patch.object(comm_trace, "_LIVE_REBUILD_COOLDOWN_S", 0),
                patch.object(comm_trace, "_build_comm_trace_db", side_effect=remove_subflows_then_build) as build,
                self.assertNoLogs(comm_trace.__name__, level="ERROR"),
            ):
                frames_during_cleanup = get_collective_frames(run_dir, ns3_dir, limit=20)
                with comm_trace._get_build_lock(db_path):
                    pass
                build.assert_called_once()
            self.assertEqual(frames_during_cleanup["snapshot_id"], current["snapshot_id"])
            with closing(sqlite3.connect(db_path)) as con:
                self.assertEqual(comm_trace._snapshot_id(con), current["snapshot_id"])
            self.assertEqual(list(run_dir.glob("comm_trace.sqlite.*.tmp")), [])

            # Fallback to cached comm_trace.sqlite when raw ns-3 CSVs have been cleaned up
            import shutil
            shutil.rmtree(ns3_dir)
            ov_cached = get_comm_trace_overview(run_dir, ns3_dir)
            self.assertTrue(ov_cached["available"])
            self.assertEqual(ov_cached["total_collectives"], 3)
            self.assertGreater(len(ov_cached["topology"].get("links") or []), 0)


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
                idx_resp = client.get("/")
                self.assertEqual(idx_resp.status_code, 200)
                self.assertEqual(idx_resp.headers.get("cache-control"), "no-cache")
                js_resp = client.get("/static/app.js")
                self.assertEqual(js_resp.status_code, 200)
                self.assertEqual(js_resp.headers.get("cache-control"), "no-cache")
                self.assertEqual(client.get("/api/defaults").status_code, 200)
                self.assertEqual(client.get("/api/meta/cli").status_code, 200)
                self.assertEqual(client.get("/api/settings").json()["max_concurrent"], 8)
                put = client.put("/api/settings", json={"max_concurrent": 4})
                self.assertEqual(put.json()["max_concurrent"], 4)
                save = client.post("/api/saved", json={"name": "draft1.json", "content": {"a": 1}})
                self.assertEqual(save.status_code, 200)
                self.assertEqual(client.get("/api/saved/draft1.json").json(), {"a": 1})

                # Profiler endpoints smoke
                inv_resp = client.get("/api/profiler/inventory")
                self.assertEqual(inv_resp.status_code, 200)
                inv = inv_resp.json()
                self.assertGreater(len(inv["hardware_cards"]), 0)
                self.assertGreater(len(inv["bundles"]), 0)

                cmd_resp = client.post("/api/profiler/command", json={
                    "cmd": "profile",
                    "model": "meta-llama/Llama-3.1-8B",
                    "hardware": "H100",
                    "tp": "1,2",
                    "exec": {"mode": "ssh", "ssh_target": "u@gpu1", "ssh_port": 22, "remote_repo": "/opt/sim", "remote_docker": True, "auto_rsync": True},
                })
                self.assertEqual(cmd_resp.status_code, 200)
                self.assertTrue(cmd_resp.json()["ok"])
                self.assertIn("rsync", cmd_resp.json()["display_rsync"])

                self.assertEqual(client.get("/api/profiler/jobs").status_code, 200)
                self.assertEqual(client.get("/api/profiler/ssh-targets").status_code, 200)


class TestWebuiProfiler(unittest.TestCase):
    def test_inventory_and_command_builder_and_archive_roundtrip(self):
        import io
        import tarfile
        from webui.profiler_manager import (
            build_profiler_command,
            build_profiler_inventory,
            export_perf_bundle,
            import_perf_archive,
        )

        inv = build_profiler_inventory(REPO_ROOT)
        hw_names = {h["name"] for h in inv["hardware_cards"]}
        self.assertIn("H100", hw_names)
        v41 = [b for b in inv["bundles"] if b["hardware"] == "H100" and b["model"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"]
        self.assertEqual(len(v41), 1)
        self.assertTrue(v41[0]["synthetic"])
        self.assertEqual(v41[0]["tp_degrees"], [1, 2, 4, 8])

        # Command builder checks
        bad = build_profiler_command({"cmd": "profile", "model": "meta-llama/Llama-3.1-8B", "hardware": "H100", "tp": "2,4"}, REPO_ROOT)
        self.assertFalse(bad["ok"])
        ok_slice = build_profiler_command(
            {"cmd": "slice", "model": "meta-llama/Llama-3.1-8B", "hardware": "H100", "tp": "1,2", "tp_refresh": 2, "group": "moe", "exec": {"mode": "docker", "gpu_devices": "0"}},
            REPO_ROOT,
        )
        self.assertTrue(ok_slice["ok"], ok_slice["errors"])
        self.assertIn("--tp-refresh", ok_slice["display_shell"])
        self.assertIn("docker", ok_slice["display_shell"])

        # Export & safe import roundtrip into temp repo
        data, fname = export_perf_bundle(REPO_ROOT, "H100", model="deepseek-ai/DeepSeek-V4.1-Flash-1017")
        self.assertTrue(fname.endswith(".tar.gz"))
        with tempfile.TemporaryDirectory() as tmp:
            res = import_perf_archive(Path(tmp), fname, data)
            self.assertTrue(res["ok"])
            self.assertGreater(res["extracted_count"], 5)
            self.assertIn("H100", res["top_dirs"])
            self.assertTrue((Path(tmp) / "profiler/perf/H100/deepseek-ai/DeepSeek-V4.1-Flash-1017/fp8/meta.yaml").is_file())

            # Reject path traversal archive
            bad_buf = io.BytesIO()
            with tarfile.open(fileobj=bad_buf, mode="w:gz") as tf:
                ti = tarfile.TarInfo("../evil.txt")
                ti.size = 3
                tf.addfile(ti, io.BytesIO(b"bad"))
            with self.assertRaises(ValueError):
                import_perf_archive(Path(tmp), "evil.tar.gz", bad_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
