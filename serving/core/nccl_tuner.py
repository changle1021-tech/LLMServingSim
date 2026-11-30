"""NCCL's algorithm/protocol choice, ported from NCCL 2.26.2.

NCCL does not measure: it picks the (algorithm, protocol) with the smallest
modelled time ``latency + bytes / bandwidth`` (``src/graph/tuning.cc``:
``ncclTopoTuneModel`` and ``ncclTopoGetAlgoTime``; ``src/enqueue.cc``:
``topoGetAlgoInfo``). This module reproduces that model for Ring and Tree with
the LL, LL128 and Simple protocols, so the simulator runs the combination NCCL
would run. NVLS Tree (``NCCL_ALGO_NVLS_TREE``, Hopper/Blackwell multi-node
allreduce) is modelled with its own bandwidth and latency rules; NVLS, CollNet
and PAT are not modelled (PAT is used only with one GPU per node).

The model needs the result of NCCL's topology search (``src/graph/search.cc``):
the channel count and the per-channel bandwidths of the ring and tree graphs.
``derive_graphs`` computes them for regular nodes (every node alike, one NVLink
domain per node, NICs shared by equal groups of GPUs) by following the search's
rules: the highest speed of NCCL's speed table that the NIC path and NVLink
carry, one channel per NIC (more when a NIC carries several), channel
duplication (``ncclTopoDupChannels``) and the tree's intra-node bandwidth raise
of the second search pass. Values taken from an ``NCCL_DEBUG=INFO`` log
(``Pattern 4, crossNic 0, nChannels 8, bw 48.000000/48.000000``) can be given
instead (``Graph``).

Besides the choice this module gives what the simulation needs from NCCL's
execution: the number of channels used (``topoGetAlgoInfo`` channel tuning and
the 16 KiB per-channel minimum of ``scheduleCollTasksToPlan``) and the chunk
size (``calcCollChunking``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, Iterable, Optional, Tuple

ALGOS = ("tree", "ring", "nvls_tree")    # NCCL_ALGO_TREE = 0, RING = 1, NVLS_TREE = 5
PROTOS = ("LL", "LL128", "Simple")       # NCCL_PROTO_LL = 0, LL128 = 1, Simple = 2
ARCHS = ("volta", "ampere", "hopper", "blackwell")
CPUS = ("intel", "amd")
# NVLS Tree runs only AllReduce (NCCL_ALGO_NVLS_TREE); AllGather/ReduceScatter use
# Ring (or NVLS/PAT/CollNet, none of which are modelled here).
OP_ALGOS = {"allreduce": ("tree", "ring", "nvls_tree"),
            "allgather": ("ring",), "reducescatter": ("ring",)}

# Latencies in us, bandwidths in GB/s (tuning.cc). NVLS Tree is Simple-only, so
# its LL/LL128 entries are 0; baseLat is 0 and the hw latencies are 25 us
# (NVLink) and 14 us (network) as in NCCL 2.26.2.
BASE_LAT = {"tree": (6.8, 14.0, 8.4), "ring": (6.6, 14.0, 8.4),
            "nvls_tree": (0.0, 0.0, 0.0)}
HW_LAT = {
    "nvlink": {"tree": (0.6, 1.25, 4.0), "ring": (0.6, 1.9, 3.4),
               "nvls_tree": (0.0, 0.0, 25.0)},
    "pci": {"tree": (1.0, 1.9, 4.0), "ring": (1.0, 2.5, 5.7),
            "nvls_tree": (0.0, 0.0, 0.0)},
    "net": {"tree": (5.0, 8.5, 14.0), "ring": (2.7, 4.0, 14.0),
            "nvls_tree": (0.0, 0.0, 14.0)},
}
# Rows: Volta / Ampere / Hopper / Blackwell; columns: 1 node, 2 nodes, more nodes.
LL_MAX_BWS = ((39.0, 39.0, 20.4), (87.7, 22.5, 19.0), (141.0, 45.0, 35.0),
              (2 * 141.0, 2 * 45.0, 2 * 35.0))
PER_CH_MAX_RING_LL128_BWS = ((20.0, 20.0, 20.0), (20.0, 20.0, 20.0), (36.7, 36.7, 36.7),
                             (2 * 36.7, 2 * 36.7, 2 * 36.7))
PER_CH_MAX_TREE_LL128_BWS = ((20.0, 20.0, 20.0), (20.0, 20.0, 20.0), (36.7, 36.7, 29.0),
                             (2 * 36.7, 2 * 36.7, 2 * 29.0))
PER_CH_MAX_TREE_BWS = ((26.5, 18.5, 10.0), (24.0, 23.6, 17.8), (38.7, 41.4, 36.0),
                       (2 * 38.7, 2 * 41.4, 2 * 36.0))
# Trees do not follow the model for medium sizes; powers of two from 64 B to 256 MB.
TREE_CORRECTION = (
    (1.0, 1.0, 1.0, 1.0, .9, .8, .7, .7, .7, .7, .6, .5, .4, .4, .5, .6, .7, .8, .9, 1.0, 1.0,
     1.0, 1.0),
    (1.0, 1.0, 1.0, 1.0, 1.0, .9, .8, .8, .8, .7, .6, .6, .6, .6, .6, .6, .8, .9, .9, .9, .9,
     1.0, 1.0),
    (.9, .9, .9, .9, .9, .9, .9, .8, .7, .6, .6, .5, .5, .5, .5, .6, .7, .8, .7, .7, .8, .9,
     .9),
)
# search.cc speed tables for multi-node graphs (GB/s per channel).
SPEEDS_INTER = {
    "volta": (48.0, 30.0, 28.0, 24.0, 20.0, 18.0, 15.0, 12.0, 10.0, 9.0, 7.0, 6.0, 5.0, 4.0,
              3.0, 2.4, 1.2, 0.24, 0.12),
    "hopper": (48.0, 45.0, 42.0, 40.0, 30.0, 24.0, 22.0, 20.0, 17.5, 15.0, 12.0, 6.0, 3.0,
               2.4, 1.2, 0.24, 0.12),
}
SPEEDS_INTER["ampere"] = SPEEDS_INTER["volta"]
SPEEDS_INTER["blackwell"] = SPEEDS_INTER["hopper"]
COMPCAP = {"volta": 70, "ampere": 80, "hopper": 90, "blackwell": 100}

# ncclTopoPathType (src/graph/topo.h). The ordering matters: NCCL's LL128 enable
# gate compares a graph's path type against these with <= (e.g. ``typeInter <=
# PATH_PXB``). ``ncclTopoGraph.typeIntra``/``typeInter`` hold these values; a NIC
# that shares a PCIe switch with a GPU makes the inter path PATH_SYS (data transits
# the CPU, no GPUDirect), which disables LL128.
PATH_LOC, PATH_NVL, PATH_NVB, PATH_C2C, PATH_PIX, PATH_PXB, PATH_PXN, PATH_PHB, \
    PATH_SYS, PATH_NET, PATH_DIS = range(11)

MAXCHANNELS = 64
SEARCH_MAX_CHANNELS = MAXCHANNELS // 2   # ringGraph->maxChannels
PCI_BW = 12.0                            # topo.h, GB/s
NCCL_STEPS = 8
# Default buffer sizes (init.cc) and their per-step chunk in data bytes.
LL_STEP_DATA = 8 * 512 * NCCL_STEPS * 16 // NCCL_STEPS // 2           # 32 KiB
LL128_STEP_DATA = 120 * 640 * NCCL_STEPS * 8 // NCCL_STEPS // 16 * 15  # 576000 B
SIMPLE_STEP = (1 << 22) // NCCL_STEPS                                  # 512 KiB
RING_CHUNK_STEPS = NCCL_STEPS // 2       # ALLREDUCE/ALLGATHER/REDUCESCATTER_CHUNKSTEPS
MAX_THREADS = {"LL": 512, "LL128": 640}  # NCCL_LL_MAX_NTHREADS, NCCL_LL128_MAX_NTHREADS
THREAD_THRESHOLD = {"LL": 8, "LL128": 8, "Simple": 64}
MIN_TRAFFIC_PER_CHANNEL = 16 << 10
TRAFFIC_PER_BYTE = {"allreduce": lambda n: 2, "allgather": lambda n: n,
                    "reducescatter": lambda n: n}


@dataclass(frozen=True)
class Graph:
    """One search result: ``channels`` x (``bw_intra``, ``bw_inter``) GB/s.
    ``pattern`` is the tree pattern: balanced (parent and child 1 on the chain's
    first GPU, child 0 on the second) or tree (all on the first)."""

    channels: int
    bw_intra: float
    bw_inter: float
    pattern: str = "balanced"
    type_intra: int = PATH_NVL   # path type inside a node (PATH_NVL = one NVLink domain)
    type_inter: int = PATH_PXN   # path type between nodes (PATH_PXN = GPUDirect; PATH_SYS = via CPU)


@dataclass(frozen=True)
class Hardware:
    """What the topology search sees on each node of a communicator."""

    gpus: int          # GPUs of the communicator per node
    nics: int          # distinct NICs those GPUs use per node
    nic_gbs: float     # GB/s per NIC
    intra_gbs: float   # GB/s per GPU into the node's NVLink domain
    arch: str = "hopper"
    cpu: str = "intel"
    inter_path: int = PATH_PXN  # path type the NIC path provides (PATH_PXN = GPUDirect)


@dataclass(frozen=True)
class Choice:
    """The (algorithm, protocol) NCCL runs and how it runs it."""

    algo: str
    proto: str
    channels: Tuple[int, ...]  # comm channel ids that carry data
    estimate_us: float          # NCCL's own model time

    @property
    def name(self) -> str:
        return f"{self.algo}/{self.proto}"


def derive_graphs(hw: Hardware) -> Tuple[Graph, Graph]:
    """Ring and tree graphs NCCL's search finds on ``hw`` (multi-node)."""
    speeds = SPEEDS_INTER[hw.arch]
    cc = COMPCAP[hw.arch]
    max_bw = hw.nic_gbs  # GPU -> NET path; PCIe is assumed not to be narrower

    # Real NCCL's search allocates 1 channel per NIC unless the NIC itself exceeds
    # the top speed tier (e.g. an 800 Gbps NIC on Hopper's 48 GB/s table); channel
    # duplication is handled separately by ncclTopoDupChannels below. Capping
    # per_nic avoids splitting a single NIC into 3-4 low-speed channels whenever
    # nic_gbs sits between discrete speed table entries.
    max_per_nic = max(1, int(hw.nic_gbs // speeds[0]))

    def channels_at(bw: float, intra: Optional[float] = None) -> int:
        per_nic = min(max_per_nic, int(hw.nic_gbs // bw))
        count = min(hw.nics * per_nic, SEARCH_MAX_CHANNELS)
        intra = bw if intra is None else intra
        if hw.gpus > 1:  # each GPU sends on NVLink in every channel but the one it ends
            count = min(count, int(hw.intra_gbs * hw.gpus // ((hw.gpus - 1) * intra)))
        return max(count, 0)

    first = next((i for i, s in enumerate(speeds) if s <= max_bw), len(speeds) - 1)
    best = None  # (total, bw, channels)
    for s in speeds[first:]:
        if best is not None and s / best[1] <= 0.49:
            break
        c = channels_at(s)
        if c and (best is None or c * s > best[0]):
            best = (c * s, s, c)
    if best is None:
        bw, chans = speeds[-1], 1
    else:
        _, bw, chans = best

    def dup(c: int, b_intra: float) -> Tuple[int, int]:
        """(channels, bandwidth divisor) of ncclTopoDupChannels."""
        if b_intra < 25.0 or (cc > 80 and b_intra < 50.0 and c > 4):
            return c, 1
        d = min(2 * c, SEARCH_MAX_CHANNELS)
        return d, math.ceil(d / c)

    rc, rf = dup(chans, bw)
    ring = Graph(rc, bw / rf, bw / rf, "ring", PATH_NVL, hw.inter_path)
    # Tree: same channel count as the ring (init.cc); the second pass raises bwIntra
    # (while below twice bwInter) as far as NVLink allows.
    tree_intra = bw
    for s in sorted(x for x in speeds if bw < x < 2 * bw):
        if channels_at(bw, s) >= chans:
            tree_intra = s
    tc, tf = dup(chans, tree_intra)
    tree = Graph(tc, tree_intra / tf, bw / tf,
                 "balanced" if hw.gpus > 1 else "tree", PATH_NVL, hw.inter_path)
    return ring, tree


def comm_channels(ring: Graph, tree: Graph, arch: str, nnodes: int,
                  min_ctas: Optional[int] = None, max_ctas: Optional[int] = None) -> int:
    """comm->nChannels after ncclTopoPostset (both trees, CTA limits)."""
    n = min(MAXCHANNELS, 2 * min(ring.channels, tree.channels))
    if COMPCAP[arch] >= 90 and nnodes > 1 and ring.bw_intra > 45.0 and n < 16:
        n = 2 * n
    n = min(n, max_ctas or MAXCHANNELS)
    return max(n, min(min_ctas or 1, MAXCHANNELS))


class Tuner:
    """NCCL's cost model for one communicator (``nranks`` over ``nnodes`` nodes)."""

    def __init__(self, nranks: int, nnodes: int, ring: Graph, tree: Graph, channels: int,
                 arch: str = "hopper", cpu: str = "intel"):
        if nnodes < 2 or nranks % nnodes:
            raise ValueError("the tuner models multi-node communicators with equal nodes")
        self.nranks, self.nnodes, self.channels = nranks, nnodes, channels
        self.ring, self.tree, self.arch, self.cpu = ring, tree, arch, cpu
        # NVLS Tree reuses the tree search graph (same channels, same bwIntra/bwInter);
        # its different bandwidth and latency are applied in the loop below.
        self.graphs = {"ring": ring, "tree": tree, "nvls_tree": tree}
        # The simulator's plain tree is slower than NCCL's model at large sizes (its
        # intra-node reduce is a serial chain, not an NVSwitch reduction). Halve the
        # plain tree's bandwidth for SELECTION only (never self.bw, which sets the
        # simulated byte count), so Ring wins the large sizes the plain-tree simulation
        # loses. NVLS Tree is unaffected (its own branch below models the NVSwitch).
        self.tree_sel_factor = 0.5 if nnodes > 2 else 1.0
        cc = COMPCAP[arch]
        ci = ARCHS.index(arch)
        i2 = nnodes - 1 if nnodes <= 2 else 2
        ll_max = LL_MAX_BWS[1 if cpu == "amd" else 0][i2]  # multi-node: CPU type
        ppn = nranks / nnodes
        net_overhead = 2.0 if cpu == "amd" else 1.0
        self.max_threads = {
            ("ring", "Simple"): 256 if ring.bw_intra * ring.channels <= PCI_BW else 512,
            ("tree", "Simple"): 512,
            ("nvls_tree", "Simple"): 512,
        }
        for a in ALGOS:
            for p in ("LL", "LL128"):
                self.max_threads[(a, p)] = MAX_THREADS[p]
        self.bw: Dict[Tuple[str, str, str], float] = {}
        self.lat: Dict[Tuple[str, str, str], float] = {}
        for op, algos in OP_ALGOS.items():
            nsteps = 2 * (nranks - 1) if op == "allreduce" else nranks - 1
            for a in algos:
                g = self.graphs[a]
                for pi, p in enumerate(PROTOS):
                    if a == "nvls_tree":
                        # NCCL_ALGO_NVLS_TREE: Simple only, disabled on a single node,
                        # and only on NVSwitch systems (Hopper/Blackwell). Per-channel
                        # bw is min(bwIntra, bwInter) for 2 nodes else min(bwIntra,
                        # bwInter/2); the 5/6 ratio (not the plain tree's .5) reflects
                        # the NVSwitch in-switch reduction. Latency is
                        # intraLat + 2*log2(nNodes)*interLat.
                        if p == "Simple" and nnodes >= 2 and cc >= 90:
                            bw = min(g.bw_intra,
                                     g.bw_inter if nnodes <= 2 else g.bw_inter / 2)
                            self.bw[(op, a, p)] = g.channels * bw * (5.0 / 6.0)
                        else:
                            self.bw[(op, a, p)] = 0.0
                        intra = HW_LAT["nvlink"][a][pi]
                        inter = HW_LAT["net"]["tree" if ppn == 1 else a][pi]
                        self.lat[(op, a, p)] = (BASE_LAT[a][pi] + intra
                                                + 2 * _log2i(nnodes) * inter)
                        continue
                    bw = g.bw_intra if nnodes <= 2 else g.bw_inter
                    bus = g.channels * bw
                    if a == "ring" and p == "LL":
                        bus = min(ll_max, bus * .5)
                    if a == "ring" and p == "LL128":
                        bus = min(bus * .92, g.channels * PER_CH_MAX_RING_LL128_BWS[ci][i2])
                    if a == "tree" and op == "allreduce":
                        bus = min(bus * .92, g.channels * PER_CH_MAX_TREE_BWS[ci][i2])
                    if a == "tree" and p == "LL":
                        bus = min(bus / 3.8, ll_max)
                    if a == "tree" and p == "LL128":
                        bus = min(bus * 120.0 / 128.0, g.channels * PER_CH_MAX_TREE_LL128_BWS[ci][i2])
                    if a == "tree" and g.pattern == "tree":
                        bus *= .85
                    # LL128 needs a fast intra-node path (NVLink or closer) and an
                    # inter-node path no slower than PXB (or PXN on Hopper+); a NIC
                    # sharing a PCIe switch with a GPU makes typeInter PATH_SYS (data
                    # transits the CPU), which disables LL128. Ported from
                    # ncclTopoTuneModel (tuning.cc); homogeneous GPUs (min==max cc).
                    if p == "LL128" and not (cc in (70, 80, 90, 100, 120)
                                             and g.type_intra <= PATH_NVB
                                             and (g.type_inter <= PATH_PXB
                                                  or (cc >= 90 and g.type_inter <= PATH_PXN))):
                        bus = 0.0
                    ratio = nranks / nsteps if a == "ring" else .5
                    self.bw[(op, a, p)] = bus * ratio
                    lat = BASE_LAT[a][pi]
                    intra = HW_LAT["nvlink"][a][pi]
                    inter = HW_LAT["net"]["tree" if ppn == 1 else a][pi]  # latencyInter = 0
                    if a == "ring":
                        overhead = net_overhead * (3 if p == "Simple" else 1)
                        intra = max(intra, overhead)
                        inter_steps = 2 * (nnodes - 1) if op == "allreduce" else nnodes - 1
                        lat += (nsteps - inter_steps) * intra + inter_steps * inter
                    else:
                        lat += 2 * ((nranks // nnodes - 1) * intra + _log2i(nnodes) * inter)
                    self.lat[(op, a, p)] = lat

    def time(self, op: str, algo: str, proto: str, nbytes: int) -> float:
        """ncclTopoGetAlgoTime in us (one op, no aggregation); -1 if unavailable."""
        bw, lat = self.bw[(op, algo, proto)], self.lat[(op, algo, proto)]
        if bw == 0:
            return -1.0
        if algo == "tree" and op == "allreduce":
            bw *= self.tree_sel_factor
        log = _log2i(nbytes >> 6)
        if algo == "tree" and op == "allreduce" and 0 <= log < 23:
            bw *= TREE_CORRECTION[PROTOS.index(proto)][log]
        if (algo == "ring" and proto == "Simple" and op == "allreduce"
                and nbytes // (self.channels * self.nranks) >= 64):
            lat *= 1.9 if COMPCAP[self.arch] < 80 else 1.4  # plateau effect of ring
        return lat + nbytes / (1000 * bw)

    def select(self, op: str, nbytes: int, algos: Iterable[str] = ALGOS,
               protos: Iterable[str] = PROTOS) -> Choice:
        """The choice NCCL makes for ``nbytes`` (nccl-tests size semantics)."""
        algos, protos = set(algos), set(protos)
        best = None
        for a in ALGOS:  # NCCL's loop order: Tree before Ring, LL before Simple
            if a not in algos or a not in OP_ALGOS[op]:
                continue
            for p in PROTOS:
                if p not in protos:
                    continue
                t = self.time(op, a, p, nbytes)
                if t >= 0 and (best is None or t < best[0]):
                    best = (t, a, p)
        if best is None:
            raise ValueError(f"no algorithm/protocol available for {op}")
        t, a, p = best
        # Channel tuning (topoGetAlgoInfo), then the 16 KiB minimum traffic per channel.
        nc, nt = self.channels, self.max_threads[(a, p)]
        threshold = THREAD_THRESHOLD[p] * (self.nranks if (a, p) == ("ring", "LL") else 1)
        while nbytes < nc * nt * threshold and nc >= 2:
            nc -= 1
        traffic = nbytes * TRAFFIC_PER_BYTE[op](self.nranks)
        per_channel = max(MIN_TRAFFIC_PER_CHANNEL, -(-traffic // nc))
        used = max(1, min(nc, -(-traffic // per_channel)))
        return Choice(a, p, tuple(range(used)), t)

    def wire_factor(self, op: str, algo: str, proto: str) -> float:
        """Bytes to simulate per data byte: the link capacity the graph has over the
        bandwidth NCCL's model gives this (algorithm, protocol). Ring Simple and
        NVLS Tree Simple carry 1x payload bytes (no LL/LL128 encoding overhead)."""
        if algo == "nvls_tree" and proto == "Simple":
            return 1.0
        g = self.graphs[algo]
        nsteps = 2 * (self.nranks - 1) if op == "allreduce" else self.nranks - 1
        raw = g.channels * (g.bw_intra if self.nnodes <= 2 else g.bw_inter)
        raw *= self.nranks / nsteps if algo == "ring" else .5
        return raw / self.bw[(op, algo, proto)]

    def chunk_bytes(self, algo: str, proto: str, channel_bytes: int) -> int:
        """Data bytes per pipeline chunk for one channel (calcCollChunking)."""
        if proto == "LL":
            return LL_STEP_DATA
        if proto == "LL128":
            chunk = LL128_STEP_DATA
            if algo == "tree":
                ppn = self.nranks / self.nnodes
                steps = 1 + _log2i(self.nnodes) + 0.1 * ppn
                while channel_bytes // chunk < steps * 64 / ppn and chunk > 131072:
                    chunk //= 2
                while channel_bytes // chunk < steps * 16 / ppn and chunk > 32768:
                    chunk //= 2
            return chunk
        return SIMPLE_STEP * (RING_CHUNK_STEPS if algo == "ring" else 1)

    def describe(self) -> dict:
        return {"ring": _graph_dict(self.ring), "tree": _graph_dict(self.tree),
                "channels": self.channels, "arch": self.arch, "cpu": self.cpu}


def _graph_dict(g: Graph) -> dict:
    return {"channels": g.channels, "bw_intra": g.bw_intra, "bw_inter": g.bw_inter,
            "pattern": g.pattern, "type_intra": g.type_intra, "type_inter": g.type_inter}


def _log2i(n: int) -> int:
    return n.bit_length() - 1 if n > 0 else -1


__all__ = ["ALGOS", "PROTOS", "ARCHS", "CPUS", "OP_ALGOS", "HW_LAT", "BASE_LAT", "Graph",
           "Hardware", "Choice", "Tuner", "derive_graphs", "comm_channels", "replace",
           "PATH_LOC", "PATH_NVL", "PATH_NVB", "PATH_C2C", "PATH_PIX", "PATH_PXB",
           "PATH_PXN", "PATH_PHB", "PATH_SYS", "PATH_NET", "PATH_DIS"]
