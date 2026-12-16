import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest

from profiler.__main__ import build_parser
from profiler.core.hooks.v41_acquisition import _layer_rows, _routed_expert_class, require_cuda
from profiler.core.moe_geometry import ExpertPlacement
from profiler.core.v41_operators import compact_config, layer_plan, make_plans


MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
CONFIG = json.loads((Path(__file__).resolve().parents[2] / "configs/model" / (MODEL + ".json")).read_text())


def plans(*args):
    return make_plans(CONFIG, build_parser().parse_args(["v41-operators", MODEL, *args]))


def test_cuda_admission_does_not_use_gpu_name(monkeypatch):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    vllm = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    assert require_cuda() == (torch, vllm)
    torch.cuda.is_available = lambda: False
    with pytest.raises(RuntimeError, match="visible CUDA device"):
        require_cuda()


def test_selected_backend_supplies_pre_routed_experts(monkeypatch):
    prefix = "vllm.model_executor.layers"
    standard = object()
    config = object()

    class Modular:
        @staticmethod
        def activation_format():
            return standard

    class Routed(Modular):
        @staticmethod
        def is_supported_config(cls, cfg, weights, activations, layout):
            assert (cls, cfg, weights, activations, layout) == (Routed, config, "mxfp4", "fp8", standard)
            return True, None

    monkeypatch.setitem(sys.modules, f"{prefix}.fused_moe.modular_kernel",
                        SimpleNamespace(FusedMoEExpertsModular=Modular,
                                        FusedMoEActivationFormat=SimpleNamespace(Standard=standard)))
    monkeypatch.setitem(sys.modules, f"{prefix}.fused_moe.oracle.mxfp4",
                        SimpleNamespace(backend_to_kernel_cls=lambda backend: [object, Routed],
                                        _backend_activation_key=lambda backend: "fp8"))
    monkeypatch.setitem(sys.modules, f"{prefix}.quantization.utils.quant_utils",
                        SimpleNamespace(kMxfp4Static="mxfp4"))
    assert _routed_expert_class(SimpleNamespace(experts_cls=object, mxfp4_backend="native"), config) is Routed
    assert _routed_expert_class(SimpleNamespace(experts_cls=Routed, mxfp4_backend="native"), config) is Routed


class RepresentativeLayers(unittest.TestCase):
    def test_all_original_cache_dependencies_survive_compaction(self):
        text = CONFIG["text_config"]
        for src in range(text["num_hidden_layers"]):
            plan = layer_plan(text, src)
            selected = plan["layers"]
            compact = compact_config(CONFIG, plan)["text_config"]
            self.assertLessEqual(len(selected), 4)
            self.assertEqual(selected[-1], src)
            for i, original in enumerate(selected):
                self.assertEqual(compact["compress_ratios"][i], text["compress_ratios"][original])
                if text["compress_ratios"][original]:
                    for field in ("kv_source_layer_ids", "index_source_layer_ids"):
                        owner = max(x for x in compact[field] if x <= i)
                        self.assertEqual(selected[owner], max(x for x in text[field] if x <= original))
                if original >= 20 and original in text["index_source_layer_ids"]:
                    self.assertEqual(selected[compact["candidate_source_layer_id"]], 20)
            self.assertEqual(len(compact["engram_layer_ids"]), len(compact["engram_num_embeddings"]))

    def test_roles_and_engram_slot(self):
        self.assertEqual([p["layer"] for p in plans()], [0, 1, 2, 3, 14, 20, 21, 24, 25])
        plan, = plans("--layer", "14")
        text = compact_config(CONFIG, plan)["text_config"]
        self.assertEqual(text["engram_num_embeddings"], CONFIG["text_config"]["engram_num_embeddings"])
        self.assertEqual(text["engram_layer_ids"][1], plan["layers"].index(14))
        self.assertGreaterEqual(text["engram_layer_ids"][0], len(plan["layers"]))
        plan, = plans("--layer", "24")
        self.assertEqual(plan["layers"], [0, 20, 24])
        self.assertEqual(plan["engram_host_table_bytes_upper_bound"], 0)

    def test_scope_filters_dependency_descendants(self):
        calls = [dict(id=i, parent=parent, class_name=name, ancestors=ancestry, scope_kind="module",
                      union_us=3, descendant_counts={"kernel": 1})
                 for i, (parent, name, ancestry) in enumerate([
                     (None, "Model", []), (0, "Layer", ["Model"]), (1, "Projection", ["Model", "Layer"]),
                     (0, "Layer", ["Model"]), (3, "Projection", ["Model", "Layer"])])]
        metadata = [dict(id=i, module_id=m) for i, m in enumerate([10, 11, 12, 13, 14])]
        result = dict(metadata={"calls": metadata}, per_call=calls, activity_ledger=[
            dict(call=i, identity=["kernel", i, 5, 8, 0, 1], duration_ns=3, ancestors=calls[i]["ancestors"])
            for i in (0, 2, 4)])
        rows = _layer_rows(result, {11: 0, 13: 24}, 24,
                           {"module": {"proj": dict(vllm="Projection", within="Layer")}})
        self.assertEqual([r["layer"] for r in rows["calls"]], [24])
        self.assertEqual([r["layer"] for r in rows["kernels"]], [None, 24])


class ExpertGeometry(unittest.TestCase):
    def test_rank_placement_and_weight_volume(self):
        for rank in range(8):
            plan, = plans("--part", "experts", "--tp", "4", "--ep", "8", "--ep-rank", str(rank))
            self.assertEqual(plan["target"]["dp"], 2)
            self.assertEqual(plan["local_ids"], list(range(rank * 48, (rank + 1) * 48)))
            self.assertEqual(plan["packed_weight_bytes"] + plan["scale_bytes"], 902430720)
            layout = ExpertPlacement(plan["global_experts"], plan["top_k"], 8, rank)
            route = layout.balanced_route(128, plan["active_experts"], plan["assignments"])
            self.assertTrue(all(len(set(row)) == 6 for row in route))
            self.assertEqual(sum(e in plan["local_ids"] for row in route for e in row), 96)

    def test_empty_local_route(self):
        plan, = plans("--part", "experts", "--ep", "8", "--active-experts", "0")
        self.assertEqual(plan["assignments"], 0)

    def test_reject_incompatible_targets(self):
        for options in (("--part", "experts", "--tp", "4", "--dp", "2", "--ep", "4"),
                        ("--part", "experts", "--ep", "8", "--ep-rank", "8"),
                        ("--part", "experts", "--ep", "8", "--history", "10"),
                        ("--part", "experts", "--tp", "4", "--ep", "7"),
                        ("--part", "experts", "--ep", "8", "--local-assignments", "769"),
                        ("--layer", "40"), ("--tp", "4")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plans(*options)
