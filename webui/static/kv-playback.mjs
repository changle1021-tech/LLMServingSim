// Build the display routes once per run. Keep all trace objects in recorded coordinates.
export function pairReceivers(gpus) {
  const decode = gpus.filter((gpu) => gpu.pd_type === "decode");
  const pairs = new Map();
  if (new Set(decode.map((gpu) => gpu.instance_idx)).size !== 1) return pairs;
  const lanes = new Map(decode.map((gpu) => [`${gpu.pp_rank}:${gpu.tp_rank}`, gpu]));
  if (lanes.size !== decode.length || decode.length !== decode[0].pp_size * decode[0].tp_size) return pairs;
  for (const gpu of gpus) {
    if (!gpu.is_shadow || gpu.tp_size !== decode[0].tp_size || gpu.pp_size !== decode[0].pp_size) continue;
    const peer = lanes.get(`${gpu.pp_rank}:${gpu.tp_rank}`);
    if (peer) pairs.set(gpu.id, { src: gpu.primary_gpu, dst: peer.id });
  }
  return pairs;
}

export function makeRoutes(topology, pairs, dump, policy) {
  const routes = new Map();
  if (!pairs.size) return routes;
  const switches = new Set(topology.switches);
  const physical = new Map();
  for (const link of topology.links) {
    const tier = link.link_class === "interconnect" ? "rdma" : link.link_class || "rdma";
    for (const [src, dst] of [[link.src, link.dst], [link.dst, link.src]]) {
      const key = `${src}:${tier}`;
      if (!physical.has(key)) physical.set(key, []);
      physical.get(key).push(dst);
    }
  }

  // A dump specifies allowed next hops, in ECMP order, toward each destination.
  const nextHops = new Map();
  const hostTiers = new Map();
  const destinations = new Set(Array.from(pairs.values(), (pair) => pair.dst));
  if (dump != null) {
    for (const line of dump.split("\n")) {
      const cols = line.trim().split(/\s+/);
      const sw = cols[0] === "switch";
      if (cols.length !== (sw ? 7 : 4)) continue;
      const src = Number(cols[sw ? 1 : 0]), dst = Number(cols[sw ? 4 : 1]);
      if (!destinations.has(dst)) continue;
      const tier = cols[2], ids = cols[sw ? 6 : 3];
      if (!sw) hostTiers.set(`${src}:${dst}`, tier);
      nextHops.set(`${src}:${dst}:${tier}`, ids.split(",").filter((id) => /^\d+$/.test(id)).map(Number));
    }
  }

  function inPool(id, spec) {
    return (spec || "").split(",").some((entry) => {
      if (!entry.trim()) return false;
      const [first, last = first] = entry.split("-").map(Number);
      return first <= id && id <= last;
    });
  }

  function findPath(src, dst) {
    let tiers = ["nvlink", "supernode", "rdma"];
    if (dump != null) {
      tiers = [hostTiers.get(`${src}:${dst}`)];
    } else if (policy) {
      if (typeof policy !== "object") return [];
      const crossPool = (inPool(src, policy.p_npus) && inPool(dst, policy.d_npus))
        || (inPool(src, policy.d_npus) && inPool(dst, policy.p_npus));
      if (crossPool) {
        const allowed = (policy.cross_pool_tiers || []).map((tier) => tier === "interconnect" ? "rdma" : tier);
        tiers = tiers.filter((tier) => allowed.includes(tier));
      }
    }
    for (const tier of tiers) {
      const queue = [src], parent = new Map([[src, null]]);
      for (let i = 0; i < queue.length; i++) {
        const node = queue[i];
        const links = physical.get(`${node}:${tier}`) || [];
        const next = dump == null ? links : nextHops.get(`${node}:${dst}:${tier}`) || [];
        for (const hop of next) {
          if (parent.has(hop) || (dump != null && !links.includes(hop))) continue;
          parent.set(hop, node);
          if (hop === dst) {
            const path = [dst];
            for (let n = node; n !== null; n = parent.get(n)) path.push(n);
            return path.reverse();
          }
          if (switches.has(hop)) queue.push(hop);
        }
      }
    }
    return [];
  }

  for (const [shadow, pair] of pairs) {
    // PXN can issue the final QP from a proxy GPU.
    const paths = new Map();
    const pathFrom = (src) => {
      if (!paths.has(src)) paths.set(src, findPath(src, pair.dst));
      return paths.get(src);
    };
    routes.set(shadow, { ...pair, shadow, pathFrom, hops: pathFrom(pair.src) });
  }
  return routes;
}

export function forCollective(routes, collective) {
  if (!collective.et_node_name?.startsWith("COMM_SEND_NODE_kv_proj_") || collective.ranks.length !== 2) return null;
  for (const rank of collective.ranks) {
    const route = routes.get(rank);
    if (route && collective.ranks.includes(route.src)) return route;
  }
  return null;
}

export function frameView(frame, route) {
  if (!route) return frame;
  // Show the end-to-end KV transfer. Count bytes at the receiver across all QPs,
  // including those outside the capped arrow sample and the final leg of PXN.
  const incoming = frame.edges.filter(([a, b]) => a === route.shadow || b === route.shadow);
  const bytes = incoming.reduce((sum, edge) => sum + edge[2], 0);
  const flows = incoming.reduce((sum, edge) => sum + edge[3], 0);
  const hops = route.hops;
  const edges = incoming.length ? hops.slice(1).map((hop, i) => [hops[i], hop, bytes, flows, 0]) : [];
  const arrows = frame.arrows.filter(([path]) => path.at(-1) === route.shadow)
    .map(() => [hops, 0]);
  return { ...frame, edges, arrows };
}

export function flowView(flow, route) {
  if (!route || flow.dst !== route.shadow) return flow;
  const hops = route.pathFrom(flow.src);
  const path = hops.join(">");
  return { ...flow, dst: route.dst, hops, path_start: path, path_end: path, projected: true };
}
