"""NCCL multi-channel flow-graph planning and custom Chakra ET generation for ns-3.

Connects LLMServingSim's packet-network topology (``ns3.links`` / ``ns3.switches``)
and logical collective groups to the ported NCCL 2.26.2 cost model
(``nccl_tuner.py``) and explicit multi-channel Ring / Tree / NVLS-Tree flow
generator (``nccl_flows.py``). Generated custom collective ``.et`` files are
cached per unique ``(op, ranks, comm_size)`` under ``<inputs_root>/ns3/nccl_custom``
and attached to workload ``COMM_COLL_NODE`` entries via the ``custom_impl``
string attribute, so persistent multi-iteration serving runs pay zero rebuild
overhead when collective shapes repeat.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import nccl_flows as nccl
from . import nccl_tuner as tuner

_DEFAULT_NCCL_NIC_GBS = 50.0
_DEFAULT_NCCL_INTRA_GBS = {
    "volta": 150.0,
    "ampere": 300.0,
    "hopper": 450.0,
    "blackwell": 900.0,
}

_OP_MAP = {
    "ALLREDUCE": "allreduce",
    "ALLGATHER": "allgather",
    "REDUCESCATTER": "reducescatter",
}

_ALLOWED_NCCL_KEYS = {
    "ops", "algo", "proto", "gpu_arch", "cpu", "pxn",
    "net_latency_us", "min_ctas", "max_ctas", "graph", "ll128",
}


def validate_nccl_config(spec) -> Optional[dict]:
    """Validate and normalize ``ns3.nccl``; return ``None`` when disabled."""
    if spec is None or spec is False:
        return None
    if spec is True:
        spec = {}
    if not isinstance(spec, dict):
        raise ValueError("ns3.nccl must be a boolean or an object")
    unknown = set(spec) - _ALLOWED_NCCL_KEYS
    if unknown:
        raise ValueError(f"Unknown ns3.nccl settings: {sorted(unknown)}")

    ops = spec.get("ops", ["allreduce", "allgather", "reducescatter"])
    if not isinstance(ops, list) or not ops or any(o not in tuner.OP_ALGOS for o in ops):
        raise ValueError("ns3.nccl.ops must be a non-empty list of allreduce, allgather, reducescatter")

    def _choices(key: str, allowed: Tuple[str, ...]) -> List[str]:
        val = spec.get(key, "auto")
        if val == "auto":
            return list(allowed)
        if not isinstance(val, list) or not val or any(v not in allowed for v in val):
            raise ValueError(f"ns3.nccl.{key} must be 'auto' or a non-empty list of {list(allowed)}")
        return [v for v in allowed if v in val]

    algos = _choices("algo", tuner.ALGOS)
    protos = _choices("proto", tuner.PROTOS)
    for op in ops:
        if not (set(tuner.OP_ALGOS[op]) & set(algos)):
            raise ValueError(f"ns3.nccl.algo has no valid algorithm for {op}")

    arch = spec.get("gpu_arch", "hopper")
    if arch not in tuner.ARCHS:
        raise ValueError(f"ns3.nccl.gpu_arch must be one of {list(tuner.ARCHS)}")
    cpu = spec.get("cpu", "intel")
    if cpu not in tuner.CPUS:
        raise ValueError(f"ns3.nccl.cpu must be one of {list(tuner.CPUS)}")

    pxn = spec.get("pxn", True)
    if not isinstance(pxn, bool):
        raise ValueError("ns3.nccl.pxn must be a boolean")

    ll128 = spec.get("ll128")
    if ll128 is not None and not isinstance(ll128, bool):
        raise ValueError("ns3.nccl.ll128 must be a boolean or null")

    net_latency_us = spec.get("net_latency_us", 0)
    if isinstance(net_latency_us, bool) or not isinstance(net_latency_us, (int, float)) or net_latency_us < 0:
        raise ValueError("ns3.nccl.net_latency_us must be a non-negative number")

    min_ctas = spec.get("min_ctas")
    max_ctas = spec.get("max_ctas")
    for name, val in (("min_ctas", min_ctas), ("max_ctas", max_ctas)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= tuner.MAXCHANNELS):
            raise ValueError(f"ns3.nccl.{name} must be an integer in 1..{tuner.MAXCHANNELS}")
    if min_ctas is not None and max_ctas is not None and min_ctas > max_ctas:
        raise ValueError("ns3.nccl.min_ctas cannot exceed max_ctas")

    graph = spec.get("graph")
    if graph is not None:
        if not isinstance(graph, dict) or set(graph) != {"ring", "tree"}:
            raise ValueError("ns3.nccl.graph must be an object with 'ring' and 'tree'")
        for kind in ("ring", "tree"):
            g = graph[kind]
            if not isinstance(g, dict):
                raise ValueError(f"ns3.nccl.graph.{kind} must be an object")
            try:
                tuner.Graph(**g)
            except TypeError as exc:
                raise ValueError(f"Invalid ns3.nccl.graph.{kind}: {exc}") from exc

    return {
        "ops": list(ops),
        "algo": algos,
        "proto": protos,
        "gpu_arch": arch,
        "cpu": cpu,
        "pxn": pxn,
        "ll128": ll128,
        "net_latency_us": float(net_latency_us),
        "min_ctas": min_ctas,
        "max_ctas": max_ctas,
        "graph": graph,
    }


def extract_topology_info(
    count: int,
    switches: Sequence[int],
    links: Sequence[dict],
) -> dict:
    """Derive server membership, NIC/rail indices, and link bandwidths from ns-3 links."""
    sw_set = set(switches)
    nv_adj: Dict[int, List[int]] = {h: [] for h in range(count)}
    nv_rates: Dict[int, float] = {}
    rdma_rates: Dict[int, float] = {}
    other_rates: Dict[int, List[float]] = {}
    nic_of: Dict[int, int] = {}
    supernode_hosts = set()

    for entry in links:
        a = int(entry["src"])
        b = int(entry["dst"])
        cls = entry.get("link_class")
        if "bandwidth_bps" in entry:
            gbs = float(entry["bandwidth_bps"]) / 8e9
        else:
            gbs = float(entry["bandwidth_gbps"]) / 8.0

        if cls == "nvlink":
            nv_adj.setdefault(a, []).append(b)
            nv_adj.setdefault(b, []).append(a)
            for endpoint in (a, b):
                if endpoint < count:
                    nv_rates[endpoint] = min(nv_rates.get(endpoint, gbs), gbs)
            continue

        if a < count and b in sw_set:
            host, sw = a, b
        elif b < count and a in sw_set:
            host, sw = b, a
        else:
            continue

        if cls == "supernode":
            supernode_hosts.add(host)
        elif cls == "rdma":
            nic_of.setdefault(host, sw)
            rdma_rates[host] = min(rdma_rates.get(host, gbs), gbs)
        elif cls is None:
            other_rates.setdefault(host, []).append(gbs)

    # Server grouping: connected components over nvlink links/switches
    node_of: Dict[int, int] = {}
    next_server = 0
    visited = set()
    for h in range(count):
        if h in visited:
            continue
        if not nv_adj.get(h):
            visited.add(h)
            node_of[h] = next_server
            next_server += 1
            continue
        stack = [h]
        visited.add(h)
        while stack:
            cur = stack.pop()
            if cur < count:
                node_of[cur] = next_server
            for nxt in nv_adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        next_server += 1

    return {
        "node_of": node_of,
        "nic_of": nic_of,
        "nv_rates": nv_rates,
        "rdma_rates": rdma_rates,
        "other_rates": other_rates,
        "supernode_hosts": supernode_hosts,
    }


def ranks_for_collective(
    logical_dims: Sequence[int],
    involved_dim: Optional[Sequence[bool]],
    npu_id: int,
) -> List[int]:
    """Return sorted global NPU ranks participating with ``npu_id`` in a collective."""
    dims = [int(d) for d in logical_dims]
    total = math.prod(dims)
    if not 0 <= npu_id < total:
        raise ValueError(f"npu_id {npu_id} out of range for logical_dims {dims}")
    if involved_dim is None:
        flags = [True] * len(dims)
    else:
        flags = [bool(v) for v in involved_dim[: len(dims)]]
        if len(flags) < len(dims):
            flags.extend([False] * (len(dims) - len(flags)))
    if all(flags):
        return list(range(total))

    # Coordinates of npu_id (dimension 0 varies fastest, matching ASTRA-Sim)
    coords = []
    rem = npu_id
    for d in dims:
        coords.append(rem % d)
        rem //= d

    ranks = [0]
    stride = 1
    for d, flag, coord in zip(dims, flags, coords):
        if flag:
            ranks = [base + c * stride for c in range(d) for base in ranks]
        else:
            ranks = [base + coord * stride for base in ranks]
        stride *= d
    ranks.sort()
    return ranks


# ---------------------------------------------------------------------------
# Chakra ET protobuf writer (uses installed chakra et_def_pb2 schema directly)
# ---------------------------------------------------------------------------

def write_custom_collective_et(
    prefix: Path,
    ranks: Sequence[int],
    flows: Sequence[nccl.Flow],
) -> None:
    """Write ``<prefix>.<global_rank>.et`` for LLMServingSim's ``ChakraImpl``.

    ``flows`` uses positions ``0..len(ranks)-1`` in ``ranks``; this writer emits
    global NPU IDs directly in ``comm_src`` / ``comm_dst`` and converts
    ``delay_us`` to nanoseconds for LLMServingSim's ``ETFeederNode::runtime()``.
    """
    from chakra.schema.protobuf.et_def_pb2 import (
        AttributeProto as ChakraAttr,
        COMM_RECV_NODE,
        COMM_SEND_NODE,
        COMP_NODE,
        GlobalMetadata,
        Node,
    )
    from chakra.src.third_party.utils.protolib import encodeMessage as encode_message

    def _make_node(
        node_id: int,
        name: str,
        node_type: int,
        attrs: Sequence,
        data_deps: Sequence[int] = (),
        duration_ns: int = 0,
    ):
        node = Node()
        node.id = node_id
        node.name = name
        node.type = node_type
        if data_deps:
            node.data_deps.extend(data_deps)
        if duration_ns:
            # LLMServingSim's ETFeederNode reads duration_micros directly as ns.
            node.duration_micros = duration_ns
        if attrs:
            node.attr.extend(attrs)
        return node

    cpu_attr = ChakraAttr(name="is_cpu_op", bool_val=False)
    per_pos: List[List] = [[] for _ in range(len(ranks))]
    for fid, src_pos, dst_pos, size, dep, *rest in flows:
        delay_us = int(rest[0]) if rest else 0
        after = rest[1] if len(rest) > 1 else None
        src_rank = int(ranks[src_pos])
        dst_rank = int(ranks[dst_pos])
        received = (dep,) if isinstance(dep, int) else (dep or ())
        deps = [2 * flow_id + 1 for flow_id in received]
        if delay_us > 0:
            wait = 2 * len(flows) + fid
            per_pos[src_pos].append(
                _make_node(wait, f"wait_{fid}", COMP_NODE, [cpu_attr], deps, duration_ns=delay_us * 1000)
            )
            deps = [wait]
        if after is not None:
            if flows[after][1] != src_pos or after >= fid:
                raise ValueError(f"flow {fid} must follow an earlier send of position {src_pos}")
            deps = deps + [2 * after]
        per_pos[src_pos].append(
            _make_node(
                2 * fid,
                f"send_{fid}",
                COMM_SEND_NODE,
                [
                    cpu_attr,
                    ChakraAttr(name="comm_size", int64_val=int(size)),
                    ChakraAttr(name="comm_src", int32_val=src_rank),
                    ChakraAttr(name="comm_dst", int32_val=dst_rank),
                    ChakraAttr(name="comm_tag", int32_val=fid + 1),
                ],
                deps,
            )
        )
        per_pos[dst_pos].append(
            _make_node(
                2 * fid + 1,
                f"recv_{fid}",
                COMM_RECV_NODE,
                [
                    cpu_attr,
                    ChakraAttr(name="comm_size", int64_val=int(size)),
                    ChakraAttr(name="comm_src", int32_val=src_rank),
                    ChakraAttr(name="comm_dst", int32_val=dst_rank),
                    ChakraAttr(name="comm_tag", int32_val=fid + 1),
                ],
            )
        )

    prefix.parent.mkdir(parents=True, exist_ok=True)
    metadata = GlobalMetadata(
        attr=[ChakraAttr(name="schema", string_val="1.0.2-chakra.0.0.4")]
    )
    for pos, rank in enumerate(ranks):
        with open(f"{prefix}.{rank}.et", "wb") as out:
            encode_message(out, metadata)
            for node in per_pos[pos] or [_make_node(0, "idle", COMP_NODE, [cpu_attr], duration_ns=1)]:
                encode_message(out, node)


class Ns3NcclPlanner:
    """Resolve workload collective nodes into cached NCCL custom flow-graph ETs."""

    def __init__(
        self,
        nccl_cfg: dict,
        logical_dims: Sequence[int],
        count: int,
        switches: Sequence[int],
        links: Sequence[dict],
        cache_dir: Path,
    ) -> None:
        self.cfg = nccl_cfg
        self.logical_dims = [int(d) for d in logical_dims]
        self.count = int(count)
        self.topo = extract_topology_info(self.count, switches, links)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._ctx_cache: Dict[Tuple[int, ...], Optional[Tuple[tuner.Tuner, List[int], float, int]]] = {}
        self._et_cache: Dict[Tuple[str, Tuple[int, ...], int], Optional[str]] = {}
        self._choice_cache: Dict[Tuple[str, Tuple[int, ...], int], Optional[tuner.Choice]] = {}
        self.cache_identity = str(self.cache_dir.resolve())

    @classmethod
    def from_manifest(cls, manifest_path: Path, nccl_options) -> Optional["Ns3NcclPlanner"]:
        cfg = validate_nccl_config(nccl_options)
        if cfg is None:
            return None
        import json

        manifest = json.loads(Path(manifest_path).read_text())
        cache_dir = Path(manifest_path).parent / "nccl_custom"
        return cls(
            cfg,
            manifest["logical_dims"],
            manifest["npu_endpoints"],
            manifest["switches"],
            manifest["links"],
            cache_dir,
        )

    def _setup(self, ranks: Tuple[int, ...]):
        if ranks in self._ctx_cache:
            return self._ctx_cache[ranks]
        if any(h in self.topo["supernode_hosts"] for h in ranks):
            self._ctx_cache[ranks] = None
            return None
        nodes = nccl.tree_layout(ranks, self.topo["node_of"])
        if nodes is None:
            self._ctx_cache[ranks] = None
            return None

        k = len(nodes[0])
        nic = [self.topo["nic_of"].get(h, i) for i, h in enumerate(nodes[0])]
        nics = list(dict.fromkeys(nic))

        rdma_vals = [self.topo["rdma_rates"][h] for h in ranks if h in self.topo["rdma_rates"]]
        if not rdma_vals:
            rdma_vals = [min(self.topo["other_rates"][h]) for h in ranks if h in self.topo["other_rates"]]
        nv_vals = [self.topo["nv_rates"][h] for h in ranks if h in self.topo["nv_rates"]]
        nic_gbs = min(rdma_vals) if rdma_vals else _DEFAULT_NCCL_NIC_GBS
        intra_gbs = min(nv_vals) if nv_vals else _DEFAULT_NCCL_INTRA_GBS[self.cfg["gpu_arch"]]

        if self.cfg["graph"] is not None:
            ring = tuner.Graph(**self.cfg["graph"]["ring"])
            tree = tuner.Graph(**self.cfg["graph"]["tree"])
        else:
            inter_path = tuner.PATH_SYS if self.cfg["ll128"] is False else tuner.PATH_PXN
            ring, tree = tuner.derive_graphs(
                tuner.Hardware(
                    gpus=k,
                    nics=len(nics),
                    nic_gbs=nic_gbs,
                    intra_gbs=intra_gbs,
                    arch=self.cfg["gpu_arch"],
                    cpu=self.cfg["cpu"],
                    inter_path=inter_path,
                )
            )
        if k == 1:
            tree = dataclasses.replace(tree, pattern="tree")
        channels = tuner.comm_channels(
            ring, tree, self.cfg["gpu_arch"], len(nodes),
            self.cfg["min_ctas"], self.cfg["max_ctas"],
        )
        model = tuner.Tuner(
            len(ranks), len(nodes), ring, tree, channels,
            self.cfg["gpu_arch"], self.cfg["cpu"],
        )
        starts = []
        for g in range(min(ring.channels, tree.channels)):
            on_nic = [i for i in range(k) if nic[i] == nics[g % len(nics)]]
            starts.append(on_nic[(g // len(nics)) % len(on_nic)])
        res = (model, starts, nic_gbs, len(nics))
        self._ctx_cache[ranks] = res
        return res

    def _plan(
        self,
        op: str,
        ranks: Tuple[int, ...],
        comm_size: int,
    ) -> Tuple[Optional[tuner.Choice], Optional[List[nccl.Flow]]]:
        ctx = self._setup(ranks)
        if ctx is None:
            return None, None
        model, starts, nic_gbs, num_nics = ctx
        # LLMServingSim comm_size: AllGather is per-rank input; AllReduce / ReduceScatter is full tensor.
        size = comm_size * len(ranks) if op == "allgather" else comm_size
        if size <= 0:
            return None, None
        choice = model.select(op, size, self.cfg["algo"], self.cfg["proto"])
        algo, proto = choice.algo, choice.proto
        search = len(starts)
        wire = model.wire_factor(op, algo, proto)
        ppn = len(ranks) // model.nnodes
        net_lat = tuner.HW_LAT["net"]["tree" if ppn == 1 else algo][tuner.PROTOS.index(proto)]
        delay = int(round(self.cfg["net_latency_us"] * net_lat / tuner.HW_LAT["net"]["ring"][2]))

        used = len(choice.channels)
        copies: Dict[tuple, int] = {}
        for c in choice.channels:
            identity = ((c // search) % 2 if algo in ("tree", "nvls_tree") else 0, c % search)
            copies[identity] = copies.get(identity, 0) + 1
        channel_bytes = size / used

        if algo == "ring":
            chunk = model.chunk_bytes(algo, proto, int(channel_bytes))
            loops = min(8, max(1, math.ceil(channel_bytes / (len(ranks) * chunk))))
            flows = nccl.ring_flows(
                op,
                ranks,
                self.topo["node_of"],
                max(1, int(round(comm_size * wire))),
                pxn=self.cfg["pxn"],
                loops=loops,
                net_latency_us=delay,
                channels=[(starts[g], n) for (_, g), n in copies.items()],
            )
            return choice, flows

        chunk = model.chunk_bytes(algo, proto, int(channel_bytes))
        chunks = min(64, max(1, math.ceil(channel_bytes / chunk)))
        channels = [
            (t, starts[g], max(1, int(round(size * wire * n / used))), chunks)
            for (t, g), n in copies.items()
        ]
        eff_nic_gbs = nic_gbs if nic_gbs > 0 else model.tree.bw_inter
        egress_per_nic = (
            (2 if model.nnodes > 2 else 1)
            * (used / max(1, num_nics))
            * (size * wire / (used * chunks))
        )
        pace_us = (
            max(1, int(round(egress_per_nic / (eff_nic_gbs * 1e3))))
            if chunks > 1 and eff_nic_gbs > 0
            else 0
        )
        flows = nccl.tree_flows(
            ranks,
            self.topo["node_of"],
            channels,
            pxn=self.cfg["pxn"],
            net_latency_us=delay,
            pattern=model.tree.pattern,
            intra="tree" if algo == "nvls_tree" else "chain",
            pace_us=pace_us,
            window=tuner.NCCL_STEPS,
        )
        return choice, flows

    def resolve(
        self,
        comm_type: str,
        comm_size: int,
        involved_dim: Optional[Sequence[bool]],
        npu_id: int,
    ) -> Optional[str]:
        """Return custom ET prefix path for a ``COMM_COLL_NODE``, or ``None`` to use built-in."""
        op = _OP_MAP.get(comm_type)
        if op is None or op not in self.cfg["ops"] or comm_size <= 0:
            return None
        ranks = tuple(ranks_for_collective(self.logical_dims, involved_dim, npu_id))
        if len(ranks) < 2:
            return None
        key = (op, ranks, int(comm_size))
        if key in self._et_cache:
            return self._et_cache[key]
        choice, flows = self._plan(op, ranks, int(comm_size))
        self._choice_cache[key] = choice
        if not flows:
            self._et_cache[key] = None
            return None
        digest = hashlib.sha256(f"{op}:{ranks}:{comm_size}".encode()).hexdigest()[:16]
        prefix = self.cache_dir / f"nccl_{op}_{comm_size}_{digest}"
        write_custom_collective_et(prefix, ranks, flows)
        meta_path = Path(f"{prefix}.meta.json")
        if not meta_path.is_file():
            meta_flows = []
            for fid, src_pos, dst_pos, size, dep, *rest in flows:
                received = [dep] if isinstance(dep, int) else list(dep or ())
                after = rest[1] if len(rest) > 1 else None
                meta_flows.append({
                    "fid": int(fid),
                    "src": int(ranks[src_pos]),
                    "dst": int(ranks[dst_pos]),
                    "size": int(size),
                    "parents": [int(x) for x in received],
                    "after": int(after) if after is not None else None,
                })
            meta_payload = {
                "op": op,
                "algo": choice.algo if choice is not None else "",
                "proto": choice.proto if choice is not None else "",
                "choice": choice.name if choice is not None else "",
                "channels": len(choice.channels) if choice is not None else 0,
                "ranks": [int(r) for r in ranks],
                "flows": meta_flows,
            }
            meta_path.write_text(json.dumps(meta_payload, separators=(",", ":")), encoding="utf-8")
        prefix_str = str(prefix)
        self._et_cache[key] = prefix_str
        return prefix_str

    def choice_for(
        self,
        comm_type: str,
        comm_size: int,
        involved_dim: Optional[Sequence[bool]],
        npu_id: int = 0,
    ) -> Optional[str]:
        op = _OP_MAP.get(comm_type)
        if op is None or op not in self.cfg["ops"] or comm_size <= 0:
            return None
        ranks = tuple(ranks_for_collective(self.logical_dims, involved_dim, npu_id))
        key = (op, ranks, int(comm_size))
        if key not in self._choice_cache:
            self.resolve(comm_type, comm_size, involved_dim, npu_id)
        choice = self._choice_cache.get(key)
        return choice.name if choice is not None else None
