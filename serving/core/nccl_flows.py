"""NCCL-style multi-channel collectives as explicit flow graphs.

Rings follow SimAI's MockNccl (SimCCL ``MockNcclGroup::genringchannels`` and
``gen*RingFlowModels``). For a group spanning ``m`` nodes with ``k`` GPUs each, a
channel that starts at local position ``s`` walks every node's GPUs from ``s``
(``s, s+1, ..., s-1``) and then moves to the next node, so channels starting at
different positions leave each node through different GPUs and rails. With PXN
the cross-node hop first moves over NVLink to the node's GPU at ``s`` and then
over that GPU's rail to the next node's GPU at ``s``, as NCCL does on
rail-optimized fabrics; without PXN the last GPU sends directly (crossing rails).
A ring step is one piece per rank; a rank forwards step ``t`` once it has
received step ``t - 1`` from its predecessor. ``loops`` splits each channel's
data into ring passes, like NCCL's chunk loop.

Trees follow NCCL 2.26.2. Across nodes there are two binary trees
(``ncclGetDtree`` in ``src/graph/trees.cc``: the second mirrors the first for an
even node count and shifts it by one for an odd count); half of the channels use
each. Inside a node a channel's GPUs form a chain from its start position. The
chain's first GPU connects to the parent node; children attach as in
``connectTrees`` (``src/graph/connect.cc``): with the balanced pattern child 1
at the first GPU and child 0 at the second, with the tree pattern both at the
first. Every channel reduces its data up to the root and broadcasts it back, in
pipelined chunks: a rank sends chunk ``j`` up once it has chunk ``j`` from all its
children, and down once it has it from its parent; the sends of one connection
leave in chunk order. With PXN a cross-node hop leaves and enters a node through
the channel's first GPU (its rail), with an NVLink hop to or from another GPU.

``net_latency_us`` delays every send that crosses nodes by a fixed time before
it starts. It stands for the endpoint work of one network step that the link
model does not see: the NCCL proxy thread noticing the data, posting the RDMA
request, the NICs reading and writing GPU memory over PCIe and the receiver
noticing completion. Links only carry wire and switch latency. In a tree the
delay overlaps with the previous chunk's transfer on the same connection.

Flows are ``(flow_id, src, dst, bytes, deps, delay_us[, after])`` with
``src``/``dst`` positions in the sorted member list, ``deps`` the flow or flows
whose arrival at ``src`` enables the send (None for none), ``delay_us`` the wait
after them, and ``after`` an earlier flow sent by ``src`` that must have left
first (chunk order on one connection).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

Dependencies = Optional[Union[int, Tuple[int, ...]]]
Flow = tuple  # (fid, src, dst, bytes, deps, delay_us) or with a trailing ``after``
STEPS = {"allreduce": lambda n: 2 * (n - 1), "allgather": lambda n: n - 1,
         "reducescatter": lambda n: n - 1}


def _nodes(hosts: Sequence[int], node_of: Dict[int, int]) -> List[List[int]]:
    by_node: Dict[int, List[int]] = {}
    for h in sorted(hosts):
        by_node.setdefault(node_of[h], []).append(h)
    return [by_node[n] for n in sorted(by_node, key=lambda n: by_node[n][0])]


def node_layout(hosts: Sequence[int], node_of: Dict[int, int]) -> Optional[List[List[int]]]:
    """Hosts per node (nodes ordered by their lowest host, hosts sorted), or None
    unless the group spans several nodes with the same GPU count (>1) on each."""
    nodes = _nodes(hosts, node_of)
    counts = {len(n) for n in nodes}
    if len(nodes) < 2 or len(counts) != 1 or counts == {1}:
        return None
    return nodes


def tree_layout(hosts: Sequence[int], node_of: Dict[int, int]) -> Optional[List[List[int]]]:
    """Like ``node_layout`` but also allows one GPU per node (NCCL trees do)."""
    nodes = _nodes(hosts, node_of)
    if len(nodes) < 2 or len({len(n) for n in nodes}) != 1:
        return None
    return nodes


def _ring(nodes: List[List[int]], start: int) -> List[int]:
    k = len(nodes[0])
    return [node[(start + j) % k] for node in nodes for j in range(k)]


def channel_rings(nodes: List[List[int]]) -> List[List[int]]:
    """Host order of each channel's ring (SimAI genringchannels)."""
    return [_ring(nodes, c) for c in range(len(nodes[0]))]


def ring_flows(op: str, hosts: Sequence[int], node_of: Dict[int, int], comm_size: int,
               pxn: bool = True, loops: int = 1, net_latency_us: int = 0,
               channels: Optional[Sequence[Tuple[int, float]]] = None) -> Optional[List[Flow]]:
    """Flow graph of ``op`` on ``hosts`` (ASTRA-sim ``comm_size`` semantics:
    allgather = per-rank input, others = whole tensor), or None when the group
    does not span several nodes with equal GPU counts. ``channels`` lists (start position, share
    of the data); the default is one equal channel per local position."""
    nodes = tree_layout(hosts, node_of)
    if nodes is None or op not in STEPS:
        return None
    members = sorted(hosts)
    pos = {h: i for i, h in enumerate(members)}
    n, k = len(members), len(nodes[0])
    if channels is None:
        channels = [(c, 1.0) for c in range(k)]
    total = sum(w for _, w in channels)
    per_rank = comm_size if op == "allgather" else comm_size / n
    steps = STEPS[op](n)
    node_index = {h: j for j, node in enumerate(nodes) for h in node}
    flows: List[Flow] = []
    for start, weight in channels:
        start %= k
        ring = _ring(nodes, start)
        piece = max(1, int(round(per_rank * weight / (total * loops))))
        for _ in range(loops):
            arrived: Dict[int, int] = {}  # ring position -> flow that last arrived there
            for _step in range(steps):
                sent: Dict[int, int] = {}
                for p, src in enumerate(ring):
                    dst = ring[(p + 1) % n]
                    dep = arrived.get(p)
                    cross = node_index[src] != node_index[dst]
                    if pxn and cross:
                        relay = nodes[node_index[src]][start]
                        if relay != src:
                            flows.append((len(flows), pos[src], pos[relay], piece, dep, 0))
                            dep = len(flows) - 1
                            src = relay
                    flows.append((len(flows), pos[src], pos[dst], piece, dep,
                                  net_latency_us if cross else 0))
                    sent[(p + 1) % n] = len(flows) - 1
                arrived = sent
    return flows


def btree(nranks: int, rank: int) -> Tuple[int, int, int, int]:
    """ncclGetBtree: (parent, child 0, child 1, which child of its parent the rank
    is); -1 for none."""
    bit = 1
    while bit < nranks:
        if bit & rank:
            break
        bit <<= 1
    if rank == 0:
        return -1, -1, (bit >> 1 if nranks > 1 else -1), -1
    up = (rank ^ bit) | (bit << 1)
    if up >= nranks:
        up = rank ^ bit
    child_type = 0 if rank < up else 1
    lowbit = bit >> 1
    down0 = -1 if lowbit == 0 else rank - lowbit
    down1 = -1 if lowbit == 0 else rank + lowbit
    while down1 >= nranks:
        down1 = -1 if lowbit == 0 else rank + lowbit
        lowbit >>= 1
    return up, down0, down1, child_type


def dtree(nranks: int, rank: int) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """ncclGetDtree: the binary tree and its mirror (even) or shift (odd)."""
    first = btree(nranks, rank)
    if nranks % 2 == 1:
        u, d0, d1, t = btree(nranks, (rank - 1 + nranks) % nranks)
        second = tuple(-1 if x == -1 else (x + 1) % nranks for x in (u, d0, d1)) + (t,)
    else:
        u, d0, d1, t = btree(nranks, nranks - 1 - rank)
        second = tuple(-1 if x == -1 else nranks - 1 - x for x in (u, d0, d1)) + (t,)
    return first, second  # type: ignore[return-value]


def tree_flows(hosts: Sequence[int], node_of: Dict[int, int],
               channels: Sequence[Tuple[int, int, int, int]], pxn: bool = True,
               net_latency_us: int = 0, pattern: str = "balanced",
               intra: str = "chain", pace_us: int = 0, window: int = 1) -> Optional[List[Flow]]:
    """Tree AllReduce flows, or None unless the group spans several equal nodes.

    ``channels`` lists (tree 0 or 1, start position, bytes, chunks): the channel
    carries ``bytes`` of the tensor in ``chunks`` pipelined pieces. ``intra`` is
    how a node's GPUs reduce among themselves: ``chain`` (a serial chain, as in
    NCCL's plain tree) or ``tree`` (a log-depth binary tree, ``ncclGetBtree``),
    which approximates NVLS Tree's NVSwitch in-switch reduction with the same
    one-copy fan-in on the head but log2(k) hops instead of k-1 serial hops.

    When ``pace_us > 0``, dependency-free chunk launches are spaced by ``pace_us``
    (the bottleneck link serialization time) so consecutive chunks do not
    round-robin share bandwidth in ns-3 while avoiding the artificial stop-and-wait
    ACK RTT stall of ``window = 1``. ``window`` bounds in-flight chunks per
    connection (e.g. ``NCCL_STEPS = 8`` for NCCL's 8-slot FIFO ring buffer)."""
    nodes = tree_layout(hosts, node_of)
    if nodes is None:
        return None
    if pattern not in ("balanced", "tree"):
        raise ValueError(f"unknown tree pattern {pattern!r}")
    if intra not in ("chain", "tree"):
        raise ValueError(f"unknown intra-node structure {intra!r}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window!r}")
    pos = {h: i for i, h in enumerate(sorted(hosts))}
    m, k = len(nodes), len(nodes[0])
    links = [dtree(m, i) for i in range(m)]
    # With a chain the two inter-node trees attach at different chain positions
    # (balanced); the binary tree always reduces into position 0.
    slot = (1, 0) if pattern == "balanced" and k > 1 and intra == "chain" else (0, 0)
    flows: List[Flow] = []

    for tree, start, channel_bytes, chunks in channels:
        chains = [[node[(start + j) % k] for j in range(k)] for node in nodes]
        up: Dict[int, int] = {}                   # rank -> the rank it reduces into
        kids: Dict[int, List[int]] = {h: [] for node in nodes for h in node}
        root = None
        for i, chain in enumerate(chains):
            if intra == "tree":
                for j in range(k):
                    p, _, _, _ = btree(k, j)
                    if p != -1:
                        up[chain[j]] = chain[p]
                        kids[chain[p]].append(chain[j])
            else:
                for a, b in zip(chain, chain[1:]):
                    up[b] = a
                    kids[a].append(b)
            parent, _, _, child_type = links[i][tree]
            if parent == -1:
                root = chain[0]
            else:
                at = chains[parent][slot[child_type]]
                up[chain[0]] = at
                kids[at].append(chain[0])
        rail = {h: chain[0] for chain in chains for h in chain}
        order: List[int] = []  # ranks bottom-up (children before their parent)
        stack = [(root, False)]
        while stack:
            r, done = stack.pop()
            if done:
                order.append(r)
            else:
                stack.append((r, True))
                stack.extend((c, False) for c in reversed(kids[r]))
        count = max(1, chunks)
        sizes = [max(1, channel_bytes // count + (j < channel_bytes % count))
                 for j in range(count)]
        sent_history: Dict[Tuple[str, int, int, int], List[int]] = {}

        def send(phase: str, src: int, dst: int, size: int, deps: Dependencies,
                 chunk_idx: int) -> int:
            """One logical send (with PXN relays); returns the flow arriving at dst."""
            hops = [src, dst]
            if pxn and node_of[src] != node_of[dst]:
                if rail[src] != src:
                    hops.insert(1, rail[src])
                if rail[dst] != dst:
                    hops.insert(len(hops) - 1, rail[dst])
            fid = None
            for hop, (a, b) in enumerate(zip(hops, hops[1:])):
                key = (phase, src, dst, hop)
                hop_delay = net_latency_us if node_of[a] != node_of[b] else 0
                if fid is None and deps is None and pace_us > 0 and chunk_idx > 0:
                    hop_delay += chunk_idx * pace_us
                flow = (len(flows), pos[a], pos[b], size, deps if fid is None else fid,
                        hop_delay)
                prevs = sent_history.setdefault(key, [])
                if len(prevs) >= window:
                    flow += (prevs[-window],)
                flows.append(flow)
                fid = len(flows) - 1
                prevs.append(fid)
            return fid

        for chunk_idx, size in enumerate(sizes):
            arrived_up: Dict[int, List[int]] = {}
            for r in order:
                if r != root:
                    got = tuple(arrived_up.get(r, ())) or None
                    arrived_up.setdefault(up[r], []).append(
                        send("up", r, up[r], size, got, chunk_idx))
            arrived_down: Dict[int, int] = {}
            for r in reversed(order):
                if r == root:
                    dep = tuple(arrived_up.get(r, ())) or None
                else:
                    dep = arrived_down[r]
                for c in kids[r]:
                    arrived_down[c] = send("down", r, c, size, dep, chunk_idx)
    return flows
