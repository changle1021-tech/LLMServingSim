import assert from "node:assert/strict";
import test from "node:test";
import { forCollective, frameView, flowView, makeRoutes, pairReceivers } from "../static/kv-playback.mjs";

const lane = { tp_size: 1, pp_size: 1, tp_rank: 0, pp_rank: 0 };
const gpus = [
  { ...lane, id: 0, instance_idx: 0, pd_type: "prefill" },
  { ...lane, id: 1, instance_idx: 0, is_shadow: true, primary_gpu: 0 },
  { ...lane, id: 2, instance_idx: 1, pd_type: "decode" },
];
const topology = {
  switches: [3, 4, 5],
  links: [[0, 3, "nvlink"], [1, 3, "nvlink"], [0, 4, "rdma"], [2, 4, "rdma"],
          [0, 5, "rdma"], [2, 5, "rdma"]].map(([src, dst, link_class]) => ({ src, dst, link_class })),
};
const frame = {
  et_node_name: "COMM_SEND_NODE_kv_proj_NONE_0_1", ranks: [0, 1],
  edges: [[0, 3, 2000, 20, 1], [1, 3, 2000, 20, 1]],
  arrows: Array.from({ length: 16 }, () => [[0, 3, 1], 1]),
};

test("project a virtual KV receiver using the run's routes and full edge counts", () => {
  const routes = makeRoutes(topology, pairReceivers(gpus), "0 2 rdma 5\nswitch 5 rdma dst 2 nexthops 2");
  const route = forCollective(routes, frame);
  const flow = { src: 0, dst: 1, sport: 10000, fct_ns: 1200, hops: [0, 3, 1], path_start: "0>3>1" };
  const original = structuredClone({ flow, frame });
  const view = flowView(flow, route);
  assert.deepEqual([view.src, view.dst, view.hops, view.path_start, view.sport, view.fct_ns], [0, 2, [0, 5, 2], "0>5>2", 10000, 1200]);
  assert.deepEqual(frameView(frame, route).edges, [[0, 5, 2000, 20, 0], [5, 2, 2000, 20, 0]]);
  assert.deepEqual(frameView(frame, route).arrows[0], [[0, 5, 2], 0]);
  assert.deepEqual({ flow, frame }, original);
  assert.equal(forCollective(routes, { ...frame, ranks: [0, 2] }), null);
  assert.equal(forCollective(routes, { ...frame, et_node_name: "COMM_SEND_NODE_pp" }), null);
});

test("respect unreachable routes and ambiguous receivers", () => {
  const pairs = pairReceivers(gpus);
  assert.deepEqual(makeRoutes(topology, pairs, null).get(1).hops, [0, 4, 2]);
  assert.deepEqual(makeRoutes(topology, pairs, "0 2 rdma -").get(1).hops, []);
  const policy = { p_npus: "0-1", d_npus: "2", cross_pool_tiers: ["supernode"] };
  assert.deepEqual(makeRoutes(topology, pairs, null, policy).get(1).hops, []);
  assert.equal(pairReceivers([...gpus, { ...gpus[2], id: 6, instance_idx: 2 }]).size, 0);
  assert.equal(pairReceivers(gpus.map((gpu) => gpu.is_shadow ? { ...gpu, tp_size: 2 } : gpu)).size, 0);
});
