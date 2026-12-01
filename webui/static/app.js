/* LLMServingSim WebUI — Single-page Config Studio */
(function () {
  "use strict";

  const DRAFT_KEY = "llmsim_webui_draft_v1";
  const TAB_KEY = "llmsim_webui_tab_v1";
  const SELECTED_RUN_KEY = "llmsim_webui_selected_run_v1";

  const GROUP_LABELS_ZH = {
    scheduling: "调度参数",
    memory: "缓存与显存",
    spec_decode: "投机解码",
    routing: "路由与 MoE",
    pim: "PIM 卸载",
    output: "输出与日志",
    other: "其他参数",
  };

  const STATUS_LABELS_ZH = {
    queued: "排队中",
    running: "运行中",
    succeeded: "已完成",
    failed: "失败",
    cancelled: "已取消",
  };

  const CLI_HELP_ZH = {
    max_num_seqs: "单个批次允许的最大并发请求（序列）数；0 表示不限制。",
    max_num_batched_tokens: "每次迭代所有请求合计处理的最大 token 预算；开启分块预填充时超长输入会跨步切分。",
    long_prefill_token_threshold: "分块预填充时单条请求每步最多消耗的 token 上限（0 = 不限制），避免长 prompt 独占批次预算。",
    num_speculative_tokens: "投机解码草稿长度 N；0 为关闭，正数指定 N，-1 使用 configs/spec_decode.json 中的公开默认值。",
    spec_acceptance_rate: "目标模型对草稿 token 的边际接受率（平均接受长度 = 1 + rate × N）；留空则用模型默认值。",
    spec_acceptance_policy: "投机解码接受长度采样策略：FIXED（固定接受率）、DECAY（随位置衰减）、CUSTOM（自定义）。",
    request_routing_policy: "多实例请求路由策略：LOAD（加权最小负载，默认）、RR（轮询）、RAND（随机）、CUSTOM（自定义）。",
    expert_routing_policy: "MoE 专家 token 路由策略：BALANCED（均衡解析近似，默认）、RR（轮询）、RAND（随机）、CUSTOM（使用 --gate-stats 实测值）。",
    gate_stats: "由 bench 记录的 gate_stats.json 路径，仅在 --expert-routing-policy=CUSTOM 时生效。",
    enable_block_copy: "对相同形状与序列结构的 Transformer 块复用 trace 行以加速仿真；随机路由需保留逐层差异时可关闭。",
    enable_prefix_caching: "开启前缀缓存（Prefix Caching），跨请求复用共享前缀的 KV Cache 块（默认开启）。",
    enable_chunked_prefill: "开启分块预填充（Chunked Prefill），将长预填充拆分到多个迭代中执行，与 vLLM V1 行为一致。",
    enable_prefix_sharing: "开启节点内多实例共享的二级前缀缓存池。",
    prefix_storage: "二级前缀缓存池的存储介质：None（仅显存）、CPU（主机内存）或 CXL。",
    enable_local_offloading: "开启权重卸载到本地 NPU 显存的访存建模（通常仅在 profile 未计入权重访存时开启）。",
    enable_attn_offloading: "将 Decode 阶段的 Attention 计算卸载到 PIM（存内计算），Prefill 仍留在 NPU 上执行。",
    enable_sub_batch_interleaving: "开启子批次交错以重叠 XPU 与 PIM 计算（需同时开启 Attention 卸载且 PP=1）。",
    reserve_full_isl: "仅当整个输入序列都能放入 KV Cache 时才准入请求，防止分块预填充过度准入导致显存抖动（默认开启）。",
    async_scheduling: "异步调度：在当前批次执行期间提前组装下一批次（默认开启，与 vLLM 异步调度行为对齐）。",
    npu_memory_utilization: "单实例可用于权重与 KV Cache 的显存比例上限（对应 vLLM 的 --gpu-memory-utilization，默认 0.9）。",
    block_size: "KV Cache 块大小（单位：token）；留空则自动读取 profile 元数据中的默认值（通常为 16）。",
    output: "逐请求延迟指标（TTFT/TPOT/ITL）输出 CSV 路径；通过 WebUI 运行时会自动保存到本次任务目录。",
    run_id: "本次仿真的唯一 ID（用于 astra-sim/inputs/runs/<run-id>）；WebUI 提交时会自动生成。",
    inputs_root: "自定义生成的 ASTRA-Sim 输入文件根目录（绝对路径）；默认写入 astra-sim/inputs/runs/<run-id>。",
    save_trace_text: "将每个批次的 trace 以可读文本形式落盘以便排查（会隐式开启 --keep-inputs，长任务可能占用数 GB 磁盘）。",
    keep_inputs: "仿真成功后保留 astra-sim/inputs/runs/<run-id> 下的 Chakra .et 与网络配置文件（ns-3 绘图需开启此项）。",
    skip_prefill: "历史兼容参数：标记请求跳过首 token 记账（不会真正跳过预填充计算）。",
    log_interval: "仿真器定期打印吞吐与显存使用日志的时间间隔（单位：秒）。",
    log_level: "日志详细程度：WARNING（最精简，默认）、INFO（每次迭代详情）、DEBUG（逐层显存与调度详情）。",
  };

  const state = {
    catalog: { models: [], hardware: [], clusters: [], workloads: [] },
    cliMeta: { groups: [], flags: [] },
    spec: {
      spec_version: 1,
      name: "",
      ns3_html_report: true,
      cluster_ref: "configs/cluster/single_node_single_instance.json",
      cluster: { num_nodes: 1, nodes: [] },
      fault: { mode: "none", path: null, config: { enabled: true, on_partition: "error", rto: { enabled: true, ib_timeout: 12, ib_retry_cnt: 7 }, faults: [] } },
      cli: { network_backend: "ns3", keep_inputs: true },
      workload: { dataset: "", num_reqs: 0 },
      monitor: { enabled: false, max_rss_gib: 48, min_available_gib: 16, timeout_s: 7200 },
    },
    stashedCollectiveLinks: null,
    activeFaultIdx: 0,
    selectedRunId: null,
    logEventSource: null,
    logBuffer: "",
    validateTimer: null,
    commViz: {
      runId: null,
      data: null,
      layout: null,
      frameIdx: 0,
      playing: false,
      timer: null,
      speedMs: 180,
      commFilter: "ALL",
      selectedFlowKey: null,
      windowRangeNs: null,
    },
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = text; }
    if (!res.ok) {
      const msg = (data && data.detail) || res.statusText || "Request failed";
      throw Object.assign(new Error(msg), { status: res.status, data });
    }
    return data;
  }

  function saveDraft() {
    try { localStorage.setItem(DRAFT_KEY, JSON.stringify(state.spec)); } catch {}
  }

  function downloadFile(filename, content, mime = "application/json") {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    const units = ["B", "KiB", "MiB", "GiB"];
    let i = 0;
    let v = bytes;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
    return `${v.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // --- Tabs ---
  function activateTab(tab) {
    const targetBtn = $(`.nav-item[data-tab="${tab}"]`);
    const targetPanel = $(`#tab-${tab}`);
    if (!targetBtn || !targetPanel) return;
    $$(".nav-item").forEach((b) => b.classList.remove("active"));
    $$(".tab-panel").forEach((p) => p.classList.remove("active"));
    targetBtn.classList.add("active");
    targetPanel.classList.add("active");
    try { localStorage.setItem(TAB_KEY, tab); } catch {}
    if (window.location.hash !== `#${tab}`) {
      history.replaceState(null, "", `#${tab}`);
    }
    if (tab !== "runs") stopCommPlayback();
    if (tab === "network") renderTopologyGraph();
    if (tab === "faults") renderFaultTopologyGraph();
    if (tab === "preview") refreshPreview();
    if (tab === "runs") refreshRuns();
  }

  function initTabs() {
    $$(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });
  }

  // --- Cluster & Instances Rendering ---
  function renderCluster() {
    const c = state.spec.cluster;
    if (!Array.isArray(c.nodes)) c.nodes = [];
    c.num_nodes = c.nodes.length;
    $("#cluster-num-nodes").value = c.num_nodes;
    $("#cluster-link-bw").value = Array.isArray(c.link_bw) ? c.link_bw.join(", ") : "";
    $("#cluster-link-lat").value = Array.isArray(c.link_latency) ? c.link_latency.join(", ") : "";

    // Topology summary
    let totalNpus = 0;
    const topoHtml = c.nodes.map((node, ni) => {
      const insts = node.instances || [];
      const chips = insts.map((inst, ii) => {
        const tp = Number(inst.tp_size || 1);
        const pp = Number(inst.pp_size || 1);
        const npus = tp * pp;
        totalNpus += npus;
        const dp = inst.dp_group ? `<span class="dp-tag">DP:${escapeHtml(inst.dp_group)}</span>` : "";
        return `<div>实例 ${ii}: ${escapeHtml(inst.model_name || "?")} (TP=${tp}, PP=${pp}, EP=${inst.ep_size || 1}, ${npus} 卡)${dp}</div>`;
      }).join("");
      return `<div class="topo-node"><strong>节点 ${ni}</strong>${chips}</div>`;
    }).join("");
    $("#topology-summary").innerHTML = `<strong>总计：${c.nodes.length} 个节点，${totalNpus} 张卡</strong> ${topoHtml}`;

    const hwMap = new Map(state.catalog.hardware.map((h) => [h.name, h]));
    const container = $("#nodes-container");
    container.innerHTML = "";

    c.nodes.forEach((node, ni) => {
      const cpu = node.cpu_mem || {};
      const card = document.createElement("div");
      card.className = "card node-card";
      card.innerHTML = `
        <div class="card-head">
          <h3>节点 ${ni}</h3>
          <div class="actions">
            <button class="btn btn-secondary btn-sm" data-act="add-inst">+ 添加实例</button>
            <button class="btn btn-secondary btn-sm" data-act="dup-node">复制节点</button>
            <button class="btn btn-danger btn-sm" data-act="del-node">删除节点</button>
          </div>
        </div>
        <div class="grid-3">
          <label class="field">
            <span>CPU 内存容量 cpu_mem.mem_size (GB)</span>
            <input type="number" step="any" data-k="mem_size" value="${cpu.mem_size ?? ""}" placeholder="默认" />
          </label>
          <label class="field">
            <span>CPU 内存带宽 cpu_mem.mem_bw (GB/s)</span>
            <input type="number" step="any" data-k="mem_bw" value="${cpu.mem_bw ?? ""}" placeholder="默认" />
          </label>
          <label class="field">
            <span>CPU 内存延迟 cpu_mem.mem_latency (ns)</span>
            <input type="number" step="any" data-k="mem_latency" value="${cpu.mem_latency ?? ""}" placeholder="0" />
          </label>
        </div>
        <div class="instances-slot"></div>
      `;

      card.querySelectorAll("input[data-k]").forEach((inp) => {
        inp.addEventListener("change", () => {
          if (!node.cpu_mem) node.cpu_mem = {};
          const v = inp.value.trim();
          if (v === "") delete node.cpu_mem[inp.dataset.k];
          else node.cpu_mem[inp.dataset.k] = Number(v);
          onSpecMutated();
        });
      });

      card.querySelector('[data-act="add-inst"]').addEventListener("click", () => {
        if (!Array.isArray(node.instances)) node.instances = [];
        node.instances.push({
          model_name: state.catalog.models[0]?.id || "meta-llama/Llama-3.1-8B",
          hardware: state.catalog.hardware[0]?.name || "RTXPRO6000",
          num_npus: 1, tp_size: 1, pp_size: 1, ep_size: 1,
        });
        node.num_instances = node.instances.length;
        renderCluster();
        onSpecMutated();
      });
      card.querySelector('[data-act="dup-node"]').addEventListener("click", () => {
        c.nodes.splice(ni + 1, 0, JSON.parse(JSON.stringify(node)));
        renderCluster();
        onSpecMutated();
      });
      card.querySelector('[data-act="del-node"]').addEventListener("click", () => {
        c.nodes.splice(ni, 1);
        renderCluster();
        onSpecMutated();
      });

      const slot = card.querySelector(".instances-slot");
      (node.instances || []).forEach((inst, ii) => {
        const npu = inst.npu_mem || {};
        const hwInfo = hwMap.get(inst.hardware);
        const modelShort = (inst.model_name || "").split("/").pop();
        const hasProfile = hwInfo && hwInfo.profiled_models.some((m) => m.toLowerCase() === (modelShort || "").toLowerCase());
        const profileHint = inst.hardware
          ? (hasProfile ? `已找到性能数据：profiler/perf/${inst.hardware}` : `未在 profiler/perf/${inst.hardware} 中找到同名目录`)
          : "";

        const modelOptions = state.catalog.models.map((m) =>
          `<option value="${escapeHtml(m.id)}" ${m.id === inst.model_name ? "selected" : ""}>${escapeHtml(m.id)}${m.is_moe ? " [MoE]" : ""}</option>`
        ).join("");
        const customModel = inst.model_name && !state.catalog.models.some((m) => m.id === inst.model_name)
          ? `<option value="${escapeHtml(inst.model_name)}" selected>${escapeHtml(inst.model_name)} (自定义)</option>` : "";

        const hwOptions = state.catalog.hardware.map((h) =>
          `<option value="${escapeHtml(h.name)}" ${h.name === inst.hardware ? "selected" : ""}>${escapeHtml(h.name)}</option>`
        ).join("");
        const customHw = inst.hardware && !hwMap.has(inst.hardware)
          ? `<option value="${escapeHtml(inst.hardware)}" selected>${escapeHtml(inst.hardware)} (自定义)</option>` : "";

        const icard = document.createElement("div");
        icard.className = "inst-card";
        icard.innerHTML = `
          <div class="card-head">
            <strong>实例 ${ii}</strong>
            <button class="btn btn-danger btn-sm" data-act="del-inst">删除</button>
          </div>
          <div class="grid-4">
            <label class="field">
              <span>模型 (model_name)</span>
              <select data-f="model_name">${customModel}${modelOptions}</select>
            </label>
            <label class="field">
              <span>硬件 (hardware)</span>
              <select data-f="hardware">${customHw}${hwOptions}</select>
              <small>${escapeHtml(profileHint)}</small>
            </label>
            <label class="field">
              <span>张量并行 tp_size</span>
              <input type="number" min="1" data-f="tp_size" value="${inst.tp_size ?? 1}" />
            </label>
            <label class="field">
              <span>流水线并行 pp_size</span>
              <input type="number" min="1" data-f="pp_size" value="${inst.pp_size ?? 1}" />
            </label>
            <label class="field">
              <span>专家并行 ep_size</span>
              <input type="number" min="1" data-f="ep_size" value="${inst.ep_size ?? 1}" />
            </label>
            <label class="field">
              <span>卡数 num_npus（自动 = TP×PP）</span>
              <input type="number" readonly value="${(inst.tp_size || 1) * (inst.pp_size || 1)}" />
            </label>
            <label class="field">
              <span>数据并行组 dp_group</span>
              <input type="text" data-f="dp_group" value="${escapeHtml(inst.dp_group ?? "")}" placeholder="无" />
            </label>
            <label class="field">
              <span>PD 分离角色 pd_type</span>
              <select data-f="pd_type">
                <option value="" ${!inst.pd_type ? "selected" : ""}>null（混部）</option>
                <option value="prefill" ${inst.pd_type === "prefill" ? "selected" : ""}>prefill（预填充）</option>
                <option value="decode" ${inst.pd_type === "decode" ? "selected" : ""}>decode（解码）</option>
              </select>
            </label>
            <label class="field">
              <span>显存容量 npu_mem.mem_size (GB)</span>
              <input type="number" step="any" data-npu="mem_size" value="${npu.mem_size ?? ""}" placeholder="硬件默认" />
            </label>
            <label class="field">
              <span>显存带宽 npu_mem.mem_bw (GB/s)</span>
              <input type="number" step="any" data-npu="mem_bw" value="${npu.mem_bw ?? ""}" placeholder="硬件默认" />
            </label>
            <label class="field">
              <span>显存延迟 npu_mem.mem_latency (ns)</span>
              <input type="number" step="any" data-npu="mem_latency" value="${npu.mem_latency ?? ""}" placeholder="0" />
            </label>
          </div>
        `;

        icard.querySelector('[data-act="del-inst"]').addEventListener("click", () => {
          node.instances.splice(ii, 1);
          node.num_instances = node.instances.length;
          renderCluster();
          onSpecMutated();
        });

        icard.querySelectorAll("[data-f]").forEach((el) => {
          el.addEventListener("change", () => {
            const k = el.dataset.f;
            if (["tp_size", "pp_size", "ep_size"].includes(k)) {
              inst[k] = Math.max(1, parseInt(el.value, 10) || 1);
              inst.num_npus = (inst.tp_size || 1) * (inst.pp_size || 1);
            } else if (k === "dp_group" || k === "pd_type") {
              const v = el.value.trim();
              if (v === "") delete inst[k];
              else inst[k] = v;
            } else {
              inst[k] = el.value;
            }
            renderCluster();
            onSpecMutated();
          });
        });

        icard.querySelectorAll("[data-npu]").forEach((el) => {
          el.addEventListener("change", () => {
            if (!inst.npu_mem) inst.npu_mem = {};
            const v = el.value.trim();
            if (v === "") delete inst.npu_mem[el.dataset.npu];
            else inst.npu_mem[el.dataset.npu] = Number(v);
            onSpecMutated();
          });
        });

        slot.appendChild(icard);
      });

      container.appendChild(card);
    });
  }

  // --- Network (ns-3) ---
  function ensureNs3() {
    if (!state.spec.cluster.ns3 || typeof state.spec.cluster.ns3 !== "object") {
      state.spec.cluster.ns3 = {};
    }
    return state.spec.cluster.ns3;
  }

  function buildDefaultNs3ForCluster(cluster) {
    const nodes = Array.isArray(cluster.nodes) ? cluster.nodes : [];
    const nodeGpuLists = [];
    let cursor = 0;
    for (const node of nodes) {
      const gpus = [];
      for (const inst of node.instances || []) {
        const cnt = Math.max(1, Number(inst.num_npus || (inst.tp_size || 1) * (inst.pp_size || 1)));
        for (let k = 0; k < cnt; k++) gpus.push(cursor++);
      }
      nodeGpuLists.push(gpus);
    }
    const totalGpus = cursor;
    if (totalGpus <= 1) {
      return {
        dump_routes: true,
        config: { CC_MODE: 1, HEADROOM_FACTOR: 3, ENABLE_NETWORK_MONITOR: 1 },
      };
    }

    const switches = [];
    const links = [];
    let nextSw = totalGpus;

    // Intra-node NVSwitch per node with >1 GPU (or when multi-node)
    const nvSwIds = [];
    for (const gpus of nodeGpuLists) {
      if (gpus.length > 1) {
        const sw = nextSw++;
        switches.push(sw);
        nvSwIds.push(sw);
        for (const g of gpus) {
          links.push({ src: g, dst: sw, bandwidth_gbps: 3600, latency_ns: 250, link_class: "nvlink" });
        }
      } else {
        nvSwIds.push(null);
      }
    }

    // Inter-node RDMA leaf-spine when there are multiple nodes
    if (nodeGpuLists.length > 1) {
      const leafIds = [];
      for (const gpus of nodeGpuLists) {
        const leaf = nextSw++;
        switches.push(leaf);
        leafIds.push(leaf);
        for (const g of gpus) {
          links.push({ src: g, dst: leaf, bandwidth_gbps: 200, latency_ns: 500, link_class: "rdma" });
        }
      }
      const spine1 = nextSw++;
      const spine2 = nextSw++;
      switches.push(spine1, spine2);
      for (const leaf of leafIds) {
        links.push({ src: leaf, dst: spine1, bandwidth_gbps: 200, latency_ns: 500, link_class: "rdma" });
        links.push({ src: leaf, dst: spine2, bandwidth_gbps: 200, latency_ns: 500, link_class: "rdma" });
      }
    }

    return {
      switches,
      links,
      max_subflows: 0,
      pxn: nodeGpuLists.length > 1 ? "sender" : "off",
      pxn_chunk: 131072,
      packet_payload_size: 1000,
      host_dispatch_latency_ns: 0,
      dump_routes: true,
      config: { CC_MODE: 1, HEADROOM_FACTOR: 3, ENABLE_NETWORK_MONITOR: 1 },
    };
  }

  function syncBackendSpecificFields(backend) {
    if (backend === "ns3") {
      if (state.spec.cluster.collective_links !== undefined) {
        state.stashedCollectiveLinks = state.spec.cluster.collective_links;
        delete state.spec.cluster.collective_links;
      }
    } else if (backend === "analytical") {
      if (state.spec.cluster.collective_links === undefined && state.stashedCollectiveLinks !== null) {
        state.spec.cluster.collective_links = state.stashedCollectiveLinks;
      }
    }
  }

  function renderTopologyGraphInto(wrap, statsEl, onEdgeClick) {
    if (!wrap) return;

    const c = state.spec.cluster || {};
    const ns3 = c.ns3 || {};
    const links = Array.isArray(ns3.links) ? ns3.links : [];
    const switches = Array.isArray(ns3.switches) ? ns3.switches.map(Number) : [];
    const switchSet = new Set(switches);

    // Build GPU -> Node ownership from cluster.nodes
    const nodeGroups = [];
    let gpuCursor = 0;
    for (let ni = 0; ni < (c.nodes || []).length; ni++) {
      const node = c.nodes[ni];
      const gpus = [];
      for (const inst of node.instances || []) {
        const cnt = Math.max(1, Number(inst.num_npus || (inst.tp_size || 1) * (inst.pp_size || 1)));
        for (let k = 0; k < cnt; k++) gpus.push(gpuCursor++);
      }
      nodeGroups.push({ nodeIdx: ni, gpus });
    }
    const totalGpus = gpuCursor;

    // Collect faulted undirected link pairs when faults are enabled
    const faultEdges = new Set();
    const f = state.spec.fault || {};
    if (f.mode !== "none" && f.config && f.config.enabled !== false) {
      for (const r of f.config.faults || []) {
        if (r.enabled === false) continue;
        const pairs = r.target?.link ? [r.target.link] : (r.target?.links || []);
        for (const p of pairs) {
          if (Array.isArray(p) && p.length === 2) {
            const a = Math.min(Number(p[0]), Number(p[1]));
            const b = Math.max(Number(p[0]), Number(p[1]));
            faultEdges.add(`${a}-${b}`);
          }
        }
      }
    }

    if (statsEl) {
      statsEl.textContent = `(${totalGpus} GPU · ${switches.length} 交换机 · ${links.length} 链路)`;
    }

    if (totalGpus === 0 && switches.length === 0) {
      wrap.innerHTML = `<div style="padding:24px;text-align:center;color:var(--muted)">暂无节点或链路数据</div>`;
      return;
    }

    // Classify switches into tiers: nvlink switches, leaf switches (connected to GPUs), spine switches (only connected to switches)
    const nvSwitches = [];
    const leafSwitches = [];
    const spineSwitches = [];
    for (const sw of switches) {
      const adj = links.filter((l) => Number(l.src) === sw || Number(l.dst) === sw);
      const hasNv = adj.some((l) => l.link_class === "nvlink");
      const touchesGpu = adj.some((l) => {
        const other = Number(l.src) === sw ? Number(l.dst) : Number(l.src);
        return !switchSet.has(other);
      });
      if (hasNv) nvSwitches.push(sw);
      else if (touchesGpu) leafSwitches.push(sw);
      else spineSwitches.push(sw);
    }

    // Layout coordinates
    const gpuGap = 64;
    const nodePad = 28;
    const nodeGap = 44;
    const marginX = 40;
    let curX = marginX;
    const pos = new Map(); // id -> {x, y}
    const nodeBoxes = [];

    const ySpine = 42;
    const yLeaf = spineSwitches.length ? 126 : 56;
    const yNv = nvSwitches.length ? (leafSwitches.length ? 212 : 126) : yLeaf;
    const yGpu = (nvSwitches.length || leafSwitches.length || spineSwitches.length) ? (yNv + 96) : 96;
    const svgH = yGpu + 58;

    for (const grp of nodeGroups) {
      const startX = curX;
      grp.gpus.forEach((gid, idx) => {
        pos.set(gid, { x: curX + nodePad + idx * gpuGap, y: yGpu });
      });
      const width = Math.max(1, grp.gpus.length - 1) * gpuGap + nodePad * 2;
      nodeBoxes.push({ nodeIdx: grp.nodeIdx, x: startX - 10, y: yGpu - 26, w: width + 20, h: 68 });
      curX += width + nodeGap;
    }
    const naturalW = curX - nodeGap + marginX;
    const svgW = Math.max(420, naturalW);

    function placeRow(ids, y) {
      if (!ids.length) return;
      // Place each switch at the average X of its already-placed neighbors (or evenly spaced)
      const placed = ids.map((id, i) => {
        const nbrXs = [];
        for (const l of links) {
          const s = Number(l.src), d = Number(l.dst);
          if (s === id && pos.has(d)) nbrXs.push(pos.get(d).x);
          else if (d === id && pos.has(s)) nbrXs.push(pos.get(s).x);
        }
        const avg = nbrXs.length ? nbrXs.reduce((a, b) => a + b, 0) / nbrXs.length : ((i + 1) * svgW) / (ids.length + 1);
        return { id, x: avg };
      });
      // Avoid exact X overlap when multiple switches share the same neighbors
      placed.sort((a, b) => a.x - b.x || a.id - b.id);
      const minGap = 96;
      for (let i = 1; i < placed.length; i++) {
        if (placed[i].x - placed[i - 1].x < minGap) {
          const mid = (placed[i].x + placed[i - 1].x) / 2;
          placed[i - 1].x = mid - minGap / 2;
          placed[i].x = mid + minGap / 2;
        }
      }
      for (const p of placed) {
        pos.set(p.id, { x: Math.max(46, Math.min(svgW - 46, p.x)), y });
      }
    }

    placeRow(nvSwitches, yNv);
    placeRow(leafSwitches, yLeaf);
    placeRow(spineSwitches, ySpine);

    const colorFor = (cls) => {
      if (cls === "nvlink") return "#2ecc71";
      if (cls === "supernode") return "#a78bfa";
      if (cls === "rdma") return "#4f8cff";
      return "#94a3b8";
    };

    const svgParts = [];
    // Node grouping boxes
    for (const nb of nodeBoxes) {
      svgParts.push(
        `<rect x="${nb.x}" y="${nb.y}" width="${nb.w}" height="${nb.h}" rx="8" fill="var(--row-hover)" stroke="var(--border)" stroke-dasharray="4 3" />`,
        `<text x="${nb.x + 8}" y="${nb.y + nb.h - 6}" fill="var(--muted)" font-size="11">节点 ${nb.nodeIdx}</text>`
      );
    }

    // Links (visible crisp line + 14px transparent hit-area for easy clicking)
    links.forEach((lk) => {
      const s = Number(lk.src), d = Number(lk.dst);
      const ps = pos.get(s), pd = pos.get(d);
      if (!ps || !pd) return;
      const key = `${Math.min(s, d)}-${Math.max(s, d)}`;
      const isFault = faultEdges.has(key);
      const stroke = isFault ? "#e74c3c" : colorFor(lk.link_class);
      const dash = isFault ? 'stroke-dasharray="5 3"' : "";
      const tip = `链路 ${s} ↔ ${d} | ${lk.link_class || "default"} | ${lk.bandwidth_gbps ?? "?"} Gbps | ${lk.latency_ns ?? "?"} ns${isFault ? " [已配置故障]" : ""}`;
      if (!switchSet.has(s) && !switchSet.has(d) && ps.y === pd.y) {
        const mx = (ps.x + pd.x) / 2;
        const my = ps.y - 28;
        const dPath = `M ${ps.x} ${ps.y} Q ${mx} ${my} ${pd.x} ${pd.y}`;
        svgParts.push(
          `<g class="topo-edge-group" data-src="${s}" data-dst="${d}" data-tip="${escapeHtml(tip)}">` +
            `<title>${escapeHtml(tip)}</title>` +
            `<path class="topo-edge-vis" d="${dPath}" fill="none" stroke="${stroke}" stroke-width="${isFault ? 2.6 : 1.7}" opacity="${isFault ? 0.95 : 0.72}" ${dash} />` +
            `<path class="topo-edge-hit" d="${dPath}" />` +
          `</g>`
        );
      } else {
        svgParts.push(
          `<g class="topo-edge-group" data-src="${s}" data-dst="${d}" data-tip="${escapeHtml(tip)}">` +
            `<title>${escapeHtml(tip)}</title>` +
            `<line class="topo-edge-vis" x1="${ps.x}" y1="${ps.y}" x2="${pd.x}" y2="${pd.y}" stroke="${stroke}" stroke-width="${isFault ? 2.6 : 1.6}" opacity="${isFault ? 0.95 : 0.65}" ${dash} />` +
            `<line class="topo-edge-hit" x1="${ps.x}" y1="${ps.y}" x2="${pd.x}" y2="${pd.y}" />` +
          `</g>`
        );
      }
    });

    // Switches
    for (const sw of switches) {
      const p = pos.get(sw);
      if (!p) continue;
      const isNv = nvSwitches.includes(sw);
      const isSpine = spineSwitches.includes(sw);
      const label = isNv ? `NVSw ${sw}` : isSpine ? `Spine ${sw}` : `Leaf ${sw}`;
      const border = isNv ? "#2ecc71" : "#4f8cff";
      svgParts.push(
        `<rect x="${p.x - 34}" y="${p.y - 13}" width="68" height="26" rx="5" fill="var(--surface)" stroke="${border}" stroke-width="1.4" />`,
        `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="var(--text)" font-size="11" font-weight="600">${label}</text>`
      );
    }

    // GPUs
    for (let g = 0; g < totalGpus; g++) {
      const p = pos.get(g);
      if (!p) continue;
      svgParts.push(
        `<circle cx="${p.x}" cy="${p.y}" r="14" fill="var(--surface-2)" stroke="var(--accent)" stroke-width="1.4" />`,
        `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="var(--text)" font-size="11" font-weight="600">${g}</text>`
      );
    }

    wrap.innerHTML =
      `<svg viewBox="0 0 ${svgW} ${svgH}" xmlns="http://www.w3.org/2000/svg">${svgParts.join("")}</svg>` +
      `<div class="topo-hover-bar">悬停任意链路查看详情并高亮，点击即可选中</div>`;

    const hoverBar = wrap.querySelector(".topo-hover-bar");
    // Hover & click edge -> caller-defined handler
    wrap.querySelectorAll(".topo-edge-group").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        if (hoverBar) hoverBar.textContent = el.dataset.tip || "";
      });
      el.addEventListener("mouseleave", () => {
        if (hoverBar) hoverBar.textContent = "悬停任意链路查看详情并高亮，点击即可选中";
      });
      el.addEventListener("click", () => {
        const s = Number(el.dataset.src);
        const d = Number(el.dataset.dst);
        if (onEdgeClick) onEdgeClick(s, d);
      });
    });
    return { svgW, svgH, totalGpus };
  }

  function renderTopologyGraph() {
    renderTopologyGraphInto($("#topo-graph-wrap"), $("#topo-graph-stats"), (s, d) => {
      if (!confirm(`是否为链路 [${s}, ${d}] 快速添加一条故障注入规则？`)) return;
      const f = state.spec.fault;
      if (f.mode === "none") f.mode = "inline";
      f.config = f.config || { enabled: true, on_partition: "warn", faults: [] };
      f.config.enabled = true;
      f.config.faults = f.config.faults || [];
      f.config.faults.push({
        id: `fault_${s}_${d}_${f.config.faults.length}`,
        enabled: true,
        target: { link: [s, d], direction: "both" },
        effect: { type: "bandwidth", bandwidth_gbps: 100 },
        schedule: { mode: "window", start_ns: 10000000, duration_ns: 5000000 },
      });
      state.activeFaultIdx = f.config.faults.length - 1;
      renderFaults();
      renderTopologyGraph();
      onSpecMutated();
      activateTab("faults");
    });
  }

  function renderFaultTopologyGraph() {
    const f = state.spec.fault || {};
    const rules = f.config?.faults || [];
    const hint = $("#fault-topo-active-hint");
    if (hint) {
      if (rules.length === 0) {
        hint.textContent = "点击链路将自动新建规则 #0";
      } else {
        const idx = Math.max(0, Math.min(state.activeFaultIdx, rules.length - 1));
        state.activeFaultIdx = idx;
        hint.textContent = `当前编辑：规则 #${idx}（${rules[idx].id || `fault_${idx}`}）`;
      }
    }
    const dims = renderTopologyGraphInto($("#fault-topo-graph-wrap"), null, (s, d) => {
      const flt = state.spec.fault;
      if (flt.mode === "none") flt.mode = "inline";
      flt.config = flt.config || { enabled: true, on_partition: "warn", faults: [] };
      flt.config.faults = flt.config.faults || [];
      if (flt.config.faults.length === 0) {
        flt.config.enabled = true;
        flt.config.faults.push({
          id: `fault_${s}_${d}`,
          enabled: true,
          target: { link: [s, d], direction: "both" },
          effect: { type: "bandwidth", bandwidth_gbps: 100 },
          schedule: { mode: "window", start_ns: 10000000, duration_ns: 5000000 },
        });
        state.activeFaultIdx = 0;
      } else {
        flt.config.enabled = true;
        const idx = Math.max(0, Math.min(state.activeFaultIdx, flt.config.faults.length - 1));
        state.activeFaultIdx = idx;
        const rule = flt.config.faults[idx];
        rule.target = rule.target || { direction: "both" };
        rule.target.link = [s, d];
      }
      renderFaults();
      onSpecMutated();
    });
    const ws = $("#fault-workspace");
    if (ws && dims) {
      // Narrow topologies (<= 8 GPUs / <= 680px wide) sit side-by-side with rules;
      // wide topologies (e.g. 16-GPU 2-node) stack on top for full horizontal clarity.
      ws.classList.toggle("side-by-side", dims.svgW <= 680 && dims.totalGpus <= 8);
    }
  }

  function renderNetwork() {
    const backend = state.spec.cli.network_backend || "ns3";
    syncBackendSpecificFields(backend);
    $("#network-backend").value = backend;
    $("#ns3-section").classList.toggle("hidden", backend !== "ns3");

    const ns3 = state.spec.cluster.ns3 || {};
    const cfg = ns3.config || {};
    $("#ns3-cc-mode").value = cfg.CC_MODE != null ? String(cfg.CC_MODE) : "";
    $("#ns3-headroom").value = cfg.HEADROOM_FACTOR ?? "";
    $("#ns3-enable-trace").value = cfg.ENABLE_TRACE != null ? String(cfg.ENABLE_TRACE) : "";
    $("#ns3-host-delay").value = ns3.host_dispatch_latency_ns ?? "";
    $("#ns3-switches").value = Array.isArray(ns3.switches) ? ns3.switches.join(", ") : "";
    $("#ns3-max-subflows").value = ns3.max_subflows ?? "";
    $("#ns3-pxn").value = ns3.pxn ?? "";
    $("#ns3-pxn-chunk").value = ns3.pxn_chunk ?? "";
    $("#ns3-payload").value = ns3.packet_payload_size ?? "";
    $("#ns3-dump-routes").value = ns3.dump_routes === true ? "true" : ns3.dump_routes === false ? "false" : "";
    $("#ns3-html-report").value = String(Boolean(state.spec.ns3_html_report));

    const tbody = $("#ns3-links-body");
    tbody.innerHTML = "";
    (ns3.links || []).forEach((lk, idx) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><input type="number" min="0" data-k="src" value="${lk.src ?? 0}" /></td>
        <td><input type="number" min="0" data-k="dst" value="${lk.dst ?? 1}" /></td>
        <td><input type="number" step="any" min="0" data-k="bandwidth_gbps" value="${lk.bandwidth_gbps ?? 200}" /></td>
        <td><input type="number" step="any" min="0" data-k="latency_ns" value="${lk.latency_ns ?? 500}" /></td>
        <td>
          <select data-k="link_class">
            <option value="" ${!lk.link_class ? "selected" : ""}>(none)</option>
            <option value="nvlink" ${lk.link_class === "nvlink" ? "selected" : ""}>nvlink</option>
            <option value="supernode" ${lk.link_class === "supernode" ? "selected" : ""}>supernode</option>
            <option value="rdma" ${lk.link_class === "rdma" ? "selected" : ""}>rdma</option>
          </select>
        </td>
        <td><button class="btn btn-danger btn-sm">×</button></td>
      `;
      tr.querySelectorAll("[data-k]").forEach((el) => {
        el.addEventListener("change", () => {
          const k = el.dataset.k;
          if (k === "link_class") {
            if (el.value === "") delete lk.link_class;
            else lk.link_class = el.value;
          } else {
            lk[k] = Number(el.value);
          }
          renderTopologyGraph();
          onSpecMutated();
        });
      });
      tr.querySelector("button").addEventListener("click", () => {
        ns3.links.splice(idx, 1);
        renderNetwork();
        onSpecMutated();
      });
      tbody.appendChild(tr);
    });
    renderTopologyGraph();
  }

  // --- Fault Injection ---
  function renderFaults() {
    const f = state.spec.fault;
    if (!f.config) f.config = { enabled: true, on_partition: "error", rto: { enabled: true, ib_timeout: 12, ib_retry_cnt: 7 }, faults: [] };
    const cfg = f.config;
    if (!Array.isArray(cfg.faults)) cfg.faults = [];

    $("#fault-mode").value = f.mode || "none";
    $("#fault-enabled").value = String(cfg.enabled !== false);
    $("#fault-on-partition").value = cfg.on_partition || "error";
    $("#fault-seed").value = cfg.seed ?? "";
    $("#fault-max-events").value = cfg.max_events ?? "";
    $("#fault-fallback").value = String(Boolean(cfg.allow_cross_tier_fallback));
    $("#fault-rto-timeout").value = cfg.rto?.ib_timeout ?? "";
    $("#fault-rto-retry").value = cfg.rto?.ib_retry_cnt ?? "";

    if (cfg.faults.length > 0) {
      state.activeFaultIdx = Math.max(0, Math.min(state.activeFaultIdx, cfg.faults.length - 1));
    } else {
      state.activeFaultIdx = 0;
    }

    const slot = $("#fault-rules-container");
    slot.innerHTML = "";
    cfg.faults.forEach((rule, idx) => {
      const target = rule.target || {};
      const effect = rule.effect || { type: "bandwidth" };
      const etype = effect.type || "bandwidth";
      const sched = rule.schedule || { mode: "window", start_ns: 0, duration_ns: 1000000 };
      const startMs = Number(((sched.start_ns ?? 0) / 1e6).toFixed(6));
      const endNs = sched.end_ns != null ? sched.end_ns : ((sched.start_ns ?? 0) + (sched.duration_ns ?? 1000000));
      const endMs = Number((endNs / 1e6).toFixed(6));
      const linkPair = Array.isArray(target.link) ? `${target.link[0]}, ${target.link[1]}` : "";
      const ns3Links = state.spec.cluster?.ns3?.links || [];
      const linkOptions = ns3Links.map((lk) => {
        const val = `${lk.src}, ${lk.dst}`;
        const sel = (Array.isArray(target.link) && Number(target.link[0]) === Number(lk.src) && Number(target.link[1]) === Number(lk.dst)) ? "selected" : "";
        return `<option value="${escapeHtml(val)}" ${sel}>${lk.src} ↔ ${lk.dst} [${escapeHtml(lk.link_class || "link")} · ${lk.bandwidth_gbps ?? "?"}G]</option>`;
      }).join("");
      const hasExactLink = Array.isArray(target.link) && ns3Links.some((lk) => Number(lk.src) === Number(target.link[0]) && Number(lk.dst) === Number(target.link[1]));
      const customLinkOpt = (linkPair && !hasExactLink) ? `<option value="${escapeHtml(linkPair)}" selected>${escapeHtml(linkPair)} (自定义)</option>` : "";
      const isActive = idx === state.activeFaultIdx;

      let effectControlsHtml = "";
      if (etype === "down") {
        effectControlsHtml = `
          <label class="field">
            <span>断链模式 (effect.mode)</span>
            <select data-r="param">
              <option value="hard" ${(effect.mode || "hard") === "hard" ? "selected" : ""}>hard（硬断链，触发重路由）</option>
              <option value="blackhole" ${effect.mode === "blackhole" ? "selected" : ""}>blackhole（黑洞静默丢包）</option>
            </select>
          </label>`;
      } else if (etype === "loss") {
        effectControlsHtml = `
          <label class="field">
            <span>丢包率 error_rate (0 ~ 1)</span>
            <input type="number" step="any" min="0" max="1" data-r="param" value="${escapeHtml(effect.error_rate ?? 0.01)}" />
          </label>`;
      } else if (etype === "bandwidth") {
        const bwByScale = effect.scale != null && effect.bandwidth_gbps == null;
        effectControlsHtml = `
          <label class="field">
            <span>带宽指定方式</span>
            <select data-r="bw_mode">
              <option value="abs" ${!bwByScale ? "selected" : ""}>绝对带宽 (bandwidth_gbps)</option>
              <option value="scale" ${bwByScale ? "selected" : ""}>相对倍率 (scale，如 0.5)</option>
            </select>
          </label>
          <label class="field">
            <span>${bwByScale ? "带宽倍率 (effect.scale)" : "目标带宽 (bandwidth_gbps)"}</span>
            <input type="number" step="any" min="0" data-r="param" value="${escapeHtml(bwByScale ? (effect.scale ?? 0.5) : (effect.bandwidth_gbps ?? 100))}" />
          </label>`;
      } else {
        const delayByScale = effect.scale != null && effect.delay_ns == null;
        effectControlsHtml = `
          <label class="field">
            <span>延迟指定方式</span>
            <select data-r="delay_mode">
              <option value="abs" ${!delayByScale ? "selected" : ""}>绝对延迟 (delay_ns)</option>
              <option value="scale" ${delayByScale ? "selected" : ""}>相对倍率 (scale，如 5.0)</option>
            </select>
          </label>
          <label class="field">
            <span>${delayByScale ? "延迟倍率 (effect.scale)" : "目标延迟 (delay_ns)"}</span>
            <input type="number" step="any" min="0" data-r="param" value="${escapeHtml(delayByScale ? (effect.scale ?? 5.0) : (effect.delay_ns ?? 10000))}" />
          </label>
          <label class="field">
            <span>随机抖动 (jitter_ns，可选)</span>
            <input type="number" step="1" min="0" data-r="jitter_ns" value="${escapeHtml(effect.jitter_ns ?? 0)}" placeholder="0" />
          </label>`;
      }

      const card = document.createElement("div");
      card.className = `card fault-rule-card${isActive ? " active-rule" : ""}`;
      card.innerHTML = `
        <div class="card-head">
          <h3>规则 #${idx} (${escapeHtml(rule.id || `fault_${idx}`)})${isActive ? ' <span class="pill pill-ok" style="margin-left:6px">当前选定</span>' : ""}</h3>
          <button class="btn btn-danger btn-sm" data-act="del">删除</button>
        </div>
        <div class="grid-4">
          <label class="field">
            <span>规则 ID (id)</span>
            <input type="text" data-r="id" value="${escapeHtml(rule.id || `fault_${idx}`)}" />
          </label>
          <label class="field">
            <span>目标链路 target.link (src, dst)</span>
            ${ns3Links.length > 0
              ? `<select data-r="link">${customLinkOpt}${linkOptions}</select>`
              : `<input type="text" data-r="link" value="${escapeHtml(linkPair)}" placeholder="例如 18, 20" />`}
          </label>
          <label class="field">
            <span>方向 target.direction</span>
            <select data-r="direction">
              <option value="both" ${(target.direction || "both") === "both" ? "selected" : ""}>both（双向）</option>
              <option value="forward" ${target.direction === "forward" ? "selected" : ""}>forward（单向）</option>
            </select>
          </label>
          <label class="field">
            <span>故障类型 effect.type</span>
            <select data-r="type">
              <option value="bandwidth" ${etype === "bandwidth" ? "selected" : ""}>bandwidth（降速）</option>
              <option value="loss" ${etype === "loss" ? "selected" : ""}>loss（丢包）</option>
              <option value="delay" ${etype === "delay" ? "selected" : ""}>delay（延迟）</option>
              <option value="down" ${etype === "down" ? "selected" : ""}>down（断链）</option>
            </select>
          </label>
          ${effectControlsHtml}
          <label class="field">
            <span>开始时间 (ms)</span>
            <input type="number" step="any" min="0" data-r="start_ms" value="${startMs}" />
            <small>写入 start_ns = ${sched.start_ns ?? 0} ns</small>
          </label>
          <label class="field">
            <span>结束时间 (ms)</span>
            <input type="number" step="any" min="0" data-r="end_ms" value="${endMs}" />
            <small>写入 end_ns = ${endNs} ns</small>
          </label>
        </div>
      `;

      card.addEventListener("click", (ev) => {
        if (ev.target.closest('[data-act="del"]')) return;
        if (state.activeFaultIdx !== idx) {
          state.activeFaultIdx = idx;
          renderFaults();
        }
      });

      card.querySelector('[data-act="del"]').addEventListener("click", () => {
        cfg.faults.splice(idx, 1);
        renderFaults();
        onSpecMutated();
      });

      card.querySelectorAll("[data-r]").forEach((el) => {
        el.addEventListener("change", () => {
          const r = el.dataset.r;
          rule.target = rule.target || {};
          rule.effect = rule.effect || { type: "bandwidth" };
          rule.schedule = rule.schedule || { mode: "window", start_ns: 0, duration_ns: 1000000 };
          if (r === "id") {
            rule.id = el.value.trim() || `fault_${idx}`;
          } else if (r === "link") {
            const parts = el.value.split(",").map((x) => parseInt(x.trim(), 10)).filter((x) => !Number.isNaN(x));
            if (parts.length === 2) rule.target.link = parts;
          } else if (r === "direction") {
            rule.target.direction = el.value;
          } else if (r === "type") {
            const nt = el.value;
            if (nt === "bandwidth") rule.effect = { type: "bandwidth", bandwidth_gbps: 100 };
            else if (nt === "loss") rule.effect = { type: "loss", error_rate: 0.01, mode: "bernoulli" };
            else if (nt === "delay") rule.effect = { type: "delay", delay_ns: 10000, jitter_ns: 0 };
            else rule.effect = { type: "down", mode: "hard" };
            renderFaults();
          } else if (r === "bw_mode") {
            if (el.value === "scale") {
              rule.effect = { type: "bandwidth", scale: 0.5 };
            } else {
              rule.effect = { type: "bandwidth", bandwidth_gbps: 100 };
            }
            renderFaults();
          } else if (r === "delay_mode") {
            const j = rule.effect.jitter_ns ?? 0;
            if (el.value === "scale") {
              rule.effect = { type: "delay", scale: 5.0, jitter_ns: j };
            } else {
              rule.effect = { type: "delay", delay_ns: 10000, jitter_ns: j };
            }
            renderFaults();
          } else if (r === "jitter_ns") {
            rule.effect.jitter_ns = Math.max(0, Math.round(Number(el.value) || 0));
          } else if (r === "param") {
            const k = rule.effect.type;
            if (k === "down") rule.effect.mode = el.value.trim() || "hard";
            else if (k === "bandwidth") {
              if (rule.effect.scale != null && rule.effect.bandwidth_gbps == null) {
                rule.effect.scale = Number(el.value);
              } else {
                rule.effect.bandwidth_gbps = Number(el.value);
              }
            } else if (k === "loss") {
              rule.effect.error_rate = Number(el.value);
              rule.effect.mode = "bernoulli";
            } else if (k === "delay") {
              if (rule.effect.scale != null && rule.effect.delay_ns == null) {
                rule.effect.scale = Number(el.value);
              } else {
                rule.effect.delay_ns = Math.max(0, Math.round(Number(el.value) || 0));
              }
            }
          } else if (r === "start_ms") {
            rule.schedule.mode = "window";
            const newStartNs = Math.max(0, Math.round(Number(el.value) * 1e6));
            const curEndNs = rule.schedule.end_ns != null
              ? rule.schedule.end_ns
              : ((rule.schedule.start_ns ?? 0) + (rule.schedule.duration_ns ?? 1000000));
            rule.schedule.start_ns = newStartNs;
            delete rule.schedule.duration_ns;
            rule.schedule.end_ns = Math.max(newStartNs + 1, curEndNs);
            renderFaults();
          } else if (r === "end_ms") {
            rule.schedule.mode = "window";
            const curStartNs = rule.schedule.start_ns ?? 0;
            const newEndNs = Math.max(curStartNs + 1, Math.round(Number(el.value) * 1e6));
            delete rule.schedule.duration_ns;
            rule.schedule.end_ns = newEndNs;
            renderFaults();
          }
          onSpecMutated();
        });
      });

      slot.appendChild(card);
    });
    renderFaultTopologyGraph();
  }

  // --- CLI Flags (Auto-rendered) ---
  function renderCliFlags() {
    const filter = ($("#cli-search").value || "").toLowerCase();
    const container = $("#cli-groups-container");
    container.innerHTML = "";

    const byGroup = new Map();
    for (const flag of state.cliMeta.flags) {
      if (flag.group === "managed") continue;
      const helpZh = CLI_HELP_ZH[flag.dest] || flag.help || "";
      if (
        filter &&
        !flag.flag.toLowerCase().includes(filter) &&
        !helpZh.toLowerCase().includes(filter) &&
        !(flag.help || "").toLowerCase().includes(filter)
      ) {
        continue;
      }
      if (!byGroup.has(flag.group)) byGroup.set(flag.group, []);
      byGroup.get(flag.group).push(flag);
    }

    for (const grp of state.cliMeta.groups) {
      const items = byGroup.get(grp.id);
      if (!items || items.length === 0) continue;

      const det = document.createElement("details");
      det.className = "card cli-group";
      det.open = true;
      const gLabel = GROUP_LABELS_ZH[grp.id] || grp.label;
      det.innerHTML = `<summary>${escapeHtml(gLabel)} (${items.length})</summary><div class="cli-grid"></div>`;
      const grid = det.querySelector(".cli-grid");

      for (const fl of items) {
        const cur = state.spec.cli[fl.dest];
        const wrap = document.createElement("label");
        wrap.className = "field";

        let controlHtml = "";
        if (fl.kind === "bool_optional") {
          const val = cur === undefined ? "" : String(Boolean(cur));
          controlHtml = `
            <select data-dest="${escapeHtml(fl.dest)}">
              <option value="" ${val === "" ? "selected" : ""}>默认 (${fl.default})</option>
              <option value="true" ${val === "true" ? "selected" : ""}>开启 (${escapeHtml(fl.flag)})</option>
              <option value="false" ${val === "false" ? "selected" : ""}>关闭 (--no-${escapeHtml(fl.flag.slice(2))})</option>
            </select>`;
        } else if (fl.kind === "store_true") {
          const val = cur === undefined ? "" : String(Boolean(cur));
          controlHtml = `
            <select data-dest="${escapeHtml(fl.dest)}">
              <option value="" ${val === "" ? "selected" : ""}>默认 (${fl.default})</option>
              <option value="true" ${val === "true" ? "selected" : ""}>开启 (${escapeHtml(fl.flag)})</option>
            </select>`;
        } else if (fl.kind === "choice") {
          const opts = (fl.choices || []).map((ch) =>
            `<option value="${escapeHtml(ch)}" ${cur === ch ? "selected" : ""}>${escapeHtml(ch)}</option>`
          ).join("");
          controlHtml = `
            <select data-dest="${escapeHtml(fl.dest)}">
              <option value="" ${cur === undefined ? "selected" : ""}>默认 (${escapeHtml(fl.default)})</option>
              ${opts}
            </select>`;
        } else {
          const type = (fl.kind === "int" || fl.kind === "float") ? "number" : "text";
          const step = fl.kind === "float" ? 'step="any"' : "";
          controlHtml = `<input type="${type}" ${step} data-dest="${escapeHtml(fl.dest)}" value="${escapeHtml(cur ?? "")}" placeholder="默认: ${escapeHtml(fl.default)}" />`;
        }

        const helpText = CLI_HELP_ZH[fl.dest] || fl.help || "";
        wrap.innerHTML = `<span><code>${escapeHtml(fl.flag)}</code></span>${controlHtml}<small>${escapeHtml(helpText)}</small>`;
        const inp = wrap.querySelector("[data-dest]");
        inp.addEventListener("change", () => {
          const raw = inp.value;
          if (raw === "") {
            delete state.spec.cli[fl.dest];
          } else if (fl.kind === "bool_optional" || fl.kind === "store_true") {
            state.spec.cli[fl.dest] = raw === "true";
          } else if (fl.kind === "int") {
            state.spec.cli[fl.dest] = parseInt(raw, 10);
          } else if (fl.kind === "float") {
            state.spec.cli[fl.dest] = parseFloat(raw);
          } else {
            state.spec.cli[fl.dest] = raw;
          }
          onSpecMutated();
        });
        grid.appendChild(wrap);
      }

      container.appendChild(det);
    }
  }

  // --- Workload & Monitor ---
  function renderWorkload() {
    const sel = $("#workload-select");
    const cur = state.spec.workload.dataset || "";
    sel.innerHTML = `<option value="">（未选择）</option>` + state.catalog.workloads.map((w) =>
      `<option value="${escapeHtml(w.path)}" ${w.path === cur ? "selected" : ""}>${escapeHtml(w.name)}（${w.num_entries} 条${w.is_agentic ? "，Agentic 会话" : ""}）</option>`
    ).join("");
    const match = state.catalog.workloads.find((w) => w.path === cur);
    $("#workload-info").textContent = match
      ? `共 ${match.num_entries} 条 · ${formatBytes(match.size_bytes)}${match.is_agentic ? " · Agentic 多轮会话" : ""}`
      : "";
    $("#workload-num-reqs").value = state.spec.workload.num_reqs ?? 0;

    const m = state.spec.monitor;
    $("#monitor-enabled").value = String(Boolean(m.enabled));
    $("#monitor-max-rss").value = m.max_rss_gib ?? 48;
    $("#monitor-min-avail").value = m.min_available_gib ?? 16;
    $("#monitor-timeout").value = m.timeout_s ?? 7200;
  }

  // --- Validation & Command Preview ---
  function scheduleValidation() {
    clearTimeout(state.validateTimer);
    state.validateTimer = setTimeout(runValidation, 400);
  }

  async function runValidation() {
    const pill = $("#validation-pill");
    const banner = $("#validation-banner");
    try {
      const res = await api("/api/validate", { method: "POST", body: JSON.stringify(state.spec) });
      if (res.ok && res.warnings.length === 0) {
        pill.className = "pill pill-ok";
        pill.textContent = "校验通过";
        banner.className = "banner hidden";
      } else if (res.ok) {
        pill.className = "pill pill-warn";
        pill.textContent = `通过 (${res.warnings.length} 条警告)`;
        banner.className = "banner banner-warn";
        banner.innerHTML = `<strong>配置警告</strong><ul>${res.warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>`;
      } else {
        pill.className = "pill pill-err";
        pill.textContent = `${res.errors.length} 项错误`;
        banner.className = "banner banner-err";
        banner.innerHTML = `<strong>校验错误</strong><ul>${res.errors.map((e) => `<li><code>${escapeHtml(e.path)}</code>: ${escapeHtml(e.msg)}</li>`).join("")}</ul>`;
      }
      return res;
    } catch (err) {
      pill.className = "pill pill-err";
      pill.textContent = "校验异常";
      banner.className = "banner banner-err";
      banner.textContent = err.message;
      return { ok: false, errors: [{ path: "/", msg: err.message }], warnings: [] };
    }
  }

  async function refreshPreview() {
    $("#raw-cluster-json").value = JSON.stringify(state.spec.cluster, null, 2);
    try {
      const res = await api("/api/command", { method: "POST", body: JSON.stringify(state.spec) });
      $("#cmd-preview").textContent = res.shell;
    } catch (err) {
      $("#cmd-preview").textContent = `# Error: ${err.message}`;
    }
  }

  function onSpecMutated() {
    saveDraft();
    scheduleValidation();
    if ($("#tab-network").classList.contains("active")) renderTopologyGraph();
    if ($("#tab-faults").classList.contains("active")) renderFaultTopologyGraph();
    if ($("#tab-preview").classList.contains("active")) refreshPreview();
  }

  function formatDuration(startIso, endIso, status) {
    if (!startIso) return status === "queued" ? "等待中" : "—";
    const t0 = Date.parse(startIso);
    if (Number.isNaN(t0)) return "—";
    const t1 = endIso ? Date.parse(endIso) : Date.now();
    if (Number.isNaN(t1)) return "—";
    const sec = Math.max(0, (t1 - t0) / 1000);
    if (sec < 60) return `${sec.toFixed(1)}s`;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    if (m < 60) return `${m}m ${s}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m ${s}s`;
  }

  function formatClock(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return "";
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  function generateHtmlWithProgress(runId, btnEl, { force = false, autoOpen = true } = {}) {
    if (!btnEl) return;
    btnEl.disabled = true;
    const origText = btnEl.textContent;
    btnEl.textContent = "生成报告中 0%";
    const url = `/api/runs/${encodeURIComponent(runId)}/plots/stream?force=${force ? "1" : "0"}`;
    const es = new EventSource(url);
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        const pct = Math.round(Number(msg.percent || 0));
        if (!msg.done) {
          btnEl.textContent = `生成报告中 ${pct}%`;
          return;
        }
        es.close();
        btnEl.disabled = false;
        if (msg.ok && msg.report) {
          if (autoOpen) {
            window.open(`/api/runs/${encodeURIComponent(runId)}/files/${encodeURIComponent(msg.report)}`, "_blank");
          }
          refreshRuns();
          if (state.selectedRunId === runId) selectRun(runId);
        } else {
          btnEl.textContent = origText;
          alert(msg.error || "生成 HTML 报告失败");
        }
      } catch {
        es.close();
        btnEl.disabled = false;
        btnEl.textContent = origText;
      }
    };
    es.onerror = () => {
      es.close();
      btnEl.disabled = false;
      btnEl.textContent = origText;
    };
  }

  // --- Runs & SSE Logs ---
  async function refreshRuns() {
    try {
      const [runs, settings] = await Promise.all([api("/api/runs"), api("/api/settings")]);
      $("#disk-usage").textContent = `webui_runs 占用：${formatBytes(settings.runs_disk_bytes)}`;
      $("#max-concurrent").value = settings.max_concurrent;

      const activeCount = runs.filter((r) => r.status === "running" || r.status === "queued").length;
      const badge = $("#running-badge");
      badge.textContent = String(activeCount);
      badge.classList.toggle("hidden", activeCount === 0);

      const tbody = $("#runs-table-body");
      tbody.innerHTML = "";
      for (const r of runs) {
        const pillCls = r.status === "succeeded" ? "pill-ok"
          : r.status === "failed" ? "pill-err"
          : r.status === "running" || r.status === "queued" ? "pill-warn" : "pill-muted";
        const statusLabel = STATUS_LABELS_ZH[r.status] || r.status;
        const durStr = formatDuration(r.started_at, r.finished_at, r.status);
        const startStr = formatClock(r.started_at || r.created_at);
        const errHint = (r.status === "failed" && r.error)
          ? `<br/><small style="color:var(--err);white-space:normal;display:inline-block;max-width:260px" title="${escapeHtml(r.error)}">${escapeHtml(r.error.length > 60 ? r.error.slice(0, 60) + "…" : r.error)}</small>`
          : "";
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong>${escapeHtml(r.name)}</strong><br/><small class="muted">${escapeHtml(r.run_id)}</small></td>
          <td><span class="pill ${pillCls}">${escapeHtml(statusLabel)}</span>${errHint}</td>
          <td><strong>${escapeHtml(durStr)}</strong>${startStr ? `<br/><small class="muted">${escapeHtml(startStr)}</small>` : ""}</td>
          <td>${escapeHtml(r.backend)}</td>
          <td>${escapeHtml((r.models || []).join(", "))}</td>
          <td class="actions">
            <button class="btn btn-secondary btn-sm" data-a="view">查看</button>
            ${(r.status === "failed" || r.status === "cancelled") ? '<button class="btn btn-secondary btn-sm" data-a="retry">重试</button>' : ""}
            ${(r.backend === "ns3" && r.status === "succeeded")
              ? (r.html_report_progress && r.html_report_progress.running
                ? `<span class="pill pill-warn">生成报告中 ${Math.round(Number(r.html_report_progress.percent || 0))}%</span>`
                : (r.has_html_report
                  ? `<a class="btn btn-primary btn-sm" style="text-decoration:none" href="/api/runs/${encodeURIComponent(r.run_id)}/files/network_dashboard.html" target="_blank">打开 HTML 报告</a>`
                  : '<button class="btn btn-secondary btn-sm" data-a="html">生成 HTML 报告</button>'))
              : ""}
            ${(r.status === "running" || r.status === "queued") ? '<button class="btn btn-danger btn-sm" data-a="cancel">取消</button>' : ""}
            <button class="btn btn-ghost btn-sm" data-a="del">删除</button>
          </td>
        `;
        tr.querySelector('[data-a="view"]').addEventListener("click", () => selectRun(r.run_id));
        const retryBtn = tr.querySelector('[data-a="retry"]');
        if (retryBtn) {
          retryBtn.addEventListener("click", async () => {
            retryBtn.disabled = true;
            try {
              const res = await api(`/api/runs/${r.run_id}/retry`, { method: "POST" });
              await refreshRuns();
              await selectRun(res.run_id);
            } catch (err) {
              alert(`重试失败：${err.message}`);
            } finally {
              retryBtn.disabled = false;
            }
          });
        }
        const htmlBtn = tr.querySelector('[data-a="html"]');
        if (htmlBtn) {
          htmlBtn.addEventListener("click", () => generateHtmlWithProgress(r.run_id, htmlBtn, { force: false }));
        }
        const cancelBtn = tr.querySelector('[data-a="cancel"]');
        if (cancelBtn) {
          cancelBtn.addEventListener("click", async () => {
            await api(`/api/runs/${r.run_id}/cancel`, { method: "POST" });
            refreshRuns();
          });
        }
        tr.querySelector('[data-a="del"]').addEventListener("click", async () => {
          if (!confirm(`确定删除任务 ${r.run_id} 及其所有产物吗？`)) return;
          await api(`/api/runs/${r.run_id}`, { method: "DELETE" });
          if (state.selectedRunId === r.run_id) state.selectedRunId = null;
          refreshRuns();
        });
        tbody.appendChild(tr);
      }
    } catch (err) {
      console.error(err);
    }
  }

  async function selectRun(runId) {
    state.selectedRunId = runId;
    try { localStorage.setItem(SELECTED_RUN_KEY, runId); } catch {}
    const [detail, files] = await Promise.all([
      api(`/api/runs/${runId}`),
      api(`/api/runs/${runId}/files`),
    ]);

    $("#detail-title").textContent = `${detail.name}（${STATUS_LABELS_ZH[detail.status] || detail.status}）`;
    const act = $("#detail-actions");
    act.innerHTML = "";

    if (detail.status === "failed" || detail.status === "cancelled") {
      const btnRetry = document.createElement("button");
      btnRetry.className = "btn btn-primary btn-sm";
      btnRetry.textContent = "重试运行";
      btnRetry.addEventListener("click", async () => {
        btnRetry.disabled = true;
        try {
          const res = await api(`/api/runs/${runId}/retry`, { method: "POST" });
          await refreshRuns();
          await selectRun(res.run_id);
        } catch (err) {
          alert(`重试失败：${err.message}`);
        } finally {
          btnRetry.disabled = false;
        }
      });
      act.appendChild(btnRetry);
    }

    if (detail.spec) {
      const btnRefill = document.createElement("button");
      btnRefill.className = "btn btn-secondary btn-sm";
      btnRefill.textContent = "回填参数到编辑器";
      btnRefill.addEventListener("click", () => {
        state.spec = JSON.parse(JSON.stringify(detail.spec));
        syncAllViews();
        $$('.nav-item[data-tab="cluster"]')[0].click();
      });
      act.appendChild(btnRefill);
    }

    if (detail.backend === "ns3") {
      const hasHtml = files.some((f) => f.path === "network_dashboard.html");
      if (detail.html_report_progress && detail.html_report_progress.running) {
        const btnLive = document.createElement("button");
        btnLive.className = "btn btn-secondary btn-sm";
        btnLive.textContent = `生成报告中 ${Math.round(Number(detail.html_report_progress.percent || 0))}%`;
        act.appendChild(btnLive);
        generateHtmlWithProgress(runId, btnLive, { force: false, autoOpen: false });
      } else if (hasHtml) {
        const link = document.createElement("a");
        link.className = "btn btn-primary btn-sm";
        link.style.textDecoration = "none";
        link.href = `/api/runs/${encodeURIComponent(runId)}/files/network_dashboard.html`;
        link.target = "_blank";
        link.textContent = "打开 HTML 报告";
        act.appendChild(link);

        const btnRegen = document.createElement("button");
        btnRegen.className = "btn btn-secondary btn-sm";
        btnRegen.textContent = "重新生成 HTML";
        btnRegen.addEventListener("click", () => generateHtmlWithProgress(runId, btnRegen, { force: true, autoOpen: true }));
        act.appendChild(btnRegen);
      } else {
        const btnPlot = document.createElement("button");
        btnPlot.className = "btn btn-secondary btn-sm";
        btnPlot.textContent = "生成 HTML 报告";
        btnPlot.addEventListener("click", () => generateHtmlWithProgress(runId, btnPlot, { force: false, autoOpen: true }));
        act.appendChild(btnPlot);
      }
    }

    // Summary metrics (structured stdout summary + CSV fallback)
    const sumDiv = $("#detail-summary");
    const ss = detail.stdout_summary;
    const blocks = [];

    if (ss) {
      const tp = ss.throughput || {};
      const pc = ss.prefix_cache || {};
      const kpis = [
        ["总请求数", tp["Total requests"]],
        ["仿真时长 (s)", tp["Total latency (s)"]],
        ["实际耗时", ss.wall_time],
        ["请求吞吐 (req/s)", tp["Request throughput (req/s)"]],
        ["总 Token 吞吐 (tok/s)", tp["Total token throughput (tok/s)"]],
        ["Prompt 吞吐 (tok/s)", tp["Average prompt throughput (tok/s)"]],
        ["生成吞吐 (tok/s)", tp["Average generation throughput (tok/s)"]],
        ["总输入 / 生成 Token", (tp["Total input tokens"] && tp["Total generated tokens"]) ? `${tp["Total input tokens"]} / ${tp["Total generated tokens"]}` : null],
        ["前缀缓存命中率", pc["Total prefix hit ratio (%)"] != null ? `${pc["Total prefix hit ratio (%)"]}%` : null],
      ].filter(([, v]) => v != null && v !== "");

      if (kpis.length) {
        blocks.push(`<div class="kpi-grid">${kpis.map(([l, v]) =>
          `<div class="kpi-card"><div class="kpi-label">${escapeHtml(l)}</div><div class="kpi-val">${escapeHtml(v)}</div></div>`
        ).join("")}</div>`);
      }

      if (ss.kv_init && ss.kv_init.length) {
        blocks.push(`<p class="muted" style="margin:4px 0 8px"><strong>KV Cache 容量：</strong>${ss.kv_init.map((k) => `实例[${escapeHtml(k.instance)}] ${escapeHtml(k.detail)}`).join("；")}</p>`);
      }

      const instEntries = Object.entries(ss.instances || {});
      if (instEntries.length) {
        const rows = instEntries.map(([iid, m]) => `<tr>
          <td>实例 [${escapeHtml(iid)}]</td>
          <td>${escapeHtml(m["Mean TTFT (ms)"] ?? "—")} / ${escapeHtml(m["Median TTFT (ms)"] ?? "—")} / ${escapeHtml(m["P99 TTFT (ms)"] ?? "—")}</td>
          <td>${escapeHtml(m["Mean TPOT (ms)"] ?? "—")} / ${escapeHtml(m["Median TPOT (ms)"] ?? "—")} / ${escapeHtml(m["P99 TPOT (ms)"] ?? "—")}</td>
          <td>${escapeHtml(m["Mean ITL (ms)"] ?? "—")} / ${escapeHtml(m["Median ITL (ms)"] ?? "—")} / ${escapeHtml(m["P99 ITL (ms)"] ?? "—")}</td>
        </tr>`).join("");
        blocks.push(`
          <table class="data-table" style="margin-bottom:10px">
            <thead>
              <tr>
                <th>实例</th>
                <th>TTFT (ms) 均值 / P50 / P99</th>
                <th>TPOT (ms) 均值 / P50 / P99</th>
                <th>ITL (ms) 均值 / P50 / P99</th>
              </tr>
            </thead>
            <tbody>${rows}</tbody>
          </table>`);
      }
    } else if (detail.summary && detail.summary.metrics && Object.keys(detail.summary.metrics).length > 0) {
      const rows = Object.entries(detail.summary.metrics).map(([k, s]) =>
        `<tr><td>${escapeHtml(k)}</td><td>${s.mean.toFixed(3)}</td><td>${s.p50.toFixed(3)}</td><td>${s.p90.toFixed(3)}</td><td>${s.p99.toFixed(3)}</td></tr>`
      ).join("");
      blocks.push(`
        <p class="muted">总请求数：${detail.summary.num_requests}</p>
        <table class="data-table">
          <thead><tr><th>指标</th><th>均值</th><th>P50</th><th>P90</th><th>P99</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>`);
    }

    // Fault injection summary for this run
    const specFault = detail.spec?.fault;
    const inlineFi = detail.spec?.cluster?.ns3?.fault_injection;
    let fiCfg = null;
    let fiMode = "none";
    if (specFault && specFault.mode && specFault.mode !== "none" && specFault.config) {
      fiCfg = specFault.config;
      fiMode = specFault.mode;
    } else if (inlineFi && typeof inlineFi === "object") {
      fiCfg = inlineFi;
      fiMode = "inline";
    }
    if (fiCfg && fiCfg.enabled !== false && Array.isArray(fiCfg.faults) && fiCfg.faults.length > 0) {
      const fRows = fiCfg.faults.filter((r) => r && r.enabled !== false).map((r, i) => {
        const tgt = r.target || {};
        const linkTxt = Array.isArray(tgt.link) ? `${tgt.link[0]} ↔ ${tgt.link[1]}`
          : Array.isArray(tgt.links) ? tgt.links.map((p) => `${p[0]}↔${p[1]}`).join(", ") : "—";
        const dirTxt = tgt.direction === "forward" ? "单向" : "双向";
        const eff = r.effect || {};
        let effTxt = eff.type || "—";
        if (eff.type === "bandwidth") {
          effTxt = eff.scale != null ? `降速 (${eff.scale}×)` : `降速 → ${eff.bandwidth_gbps} Gbps`;
        } else if (eff.type === "loss") {
          effTxt = `丢包 (${(Number(eff.error_rate || 0) * 100).toFixed(2)}%)`;
        } else if (eff.type === "delay") {
          const baseD = eff.scale != null ? `${eff.scale}×` : `${eff.delay_ns} ns`;
          const jit = eff.jitter_ns ? `，抖动 ${eff.jitter_ns} ns` : "";
          effTxt = `延迟 (${baseD}${jit})`;
        } else if (eff.type === "down") {
          effTxt = eff.mode === "blackhole" ? "断链 (blackhole 黑洞)" : "断链 (hard 硬断)";
        }
        const sc = r.schedule || {};
        const sMs = ((sc.start_ns ?? 0) / 1e6).toFixed(2);
        const eNs = sc.end_ns != null ? sc.end_ns : (sc.duration_ns != null ? (sc.start_ns ?? 0) + sc.duration_ns : null);
        const winTxt = eNs != null ? `${sMs} ms ~ ${(eNs / 1e6).toFixed(2)} ms` : `${sMs} ms ~ 结束`;
        return `<tr><td>${escapeHtml(r.id || `fault_${i}`)}</td><td>${escapeHtml(linkTxt)} (${dirTxt})</td><td>${escapeHtml(effTxt)}</td><td>${escapeHtml(winTxt)}</td></tr>`;
      }).join("");
      if (fRows) {
        blocks.push(`
          <div style="margin-bottom:10px">
            <p class="muted" style="margin:4px 0 6px"><strong>已注入故障（${escapeHtml(fiMode)}，分区策略：${escapeHtml(fiCfg.on_partition || "error")}）：</strong></p>
            <table class="data-table">
              <thead><tr><th>规则 ID</th><th>目标链路</th><th>故障效果</th><th>生效时间窗口</th></tr></thead>
              <tbody>${fRows}</tbody>
            </table>
          </div>`);
      }
    } else if (fiCfg && fiCfg.enabled === false && Array.isArray(fiCfg.faults) && fiCfg.faults.length > 0) {
      blocks.push(`<p class="muted" style="margin:4px 0 8px"><strong>故障注入：</strong>未生效（配置了 ${fiCfg.faults.length} 条规则，但全局开关 enabled=false）</p>`);
    } else if (detail.backend === "ns3") {
      blocks.push(`<p class="muted" style="margin:4px 0 8px"><strong>故障注入：</strong>无（正常运行）</p>`);
    }

    if (detail.error) {
      blocks.unshift(`<div class="banner banner-err"><strong>失败原因：</strong>${escapeHtml(detail.error)}</div>`);
    }
    sumDiv.innerHTML = blocks.join("");

    // Files
    const fDiv = $("#detail-files");
    fDiv.innerHTML = `<h4>产物文件 (${files.length})</h4>` + files.map((f) =>
      `<div><a href="/api/runs/${encodeURIComponent(runId)}/files/${encodeURIComponent(f.path)}" target="_blank" style="color:var(--accent)">${escapeHtml(f.path)}</a> <span class="muted">(${formatBytes(f.size_bytes)})</span></div>`
    ).join("");

    // Communication topology timeline playback
    const hasNs3Comm = detail.backend === "ns3" && files.some((f) =>
      f.path === "ns3/output/port_bandwidth.csv" || f.path === "ns3/output/fct.txt"
    );
    if (hasNs3Comm) {
      loadCommTimeline(runId).catch((err) => {
        const box = $("#detail-comm-viz");
        if (box) {
          box.classList.remove("hidden");
          box.innerHTML = `<div class="muted">通信拓扑时序加载失败：${escapeHtml(err.message)}</div>`;
        }
      });
    } else {
      stopCommPlayback();
      const box = $("#detail-comm-viz");
      if (box) {
        box.classList.add("hidden");
        box.innerHTML = "";
      }
    }

    startLogStream(runId);
  }

  // --- Communication Topology Timeline Playback ---
  function stopCommPlayback() {
    const cv = state.commViz;
    cv.playing = false;
    if (cv.timer) {
      clearInterval(cv.timer);
      cv.timer = null;
    }
    const btn = $("#comm-btn-play");
    if (btn) btn.textContent = "▶ 播放";
  }

  function formatNs(ns) {
    if (ns == null || Number.isNaN(ns)) return "—";
    if (ns >= 1e9) return `${(ns / 1e9).toFixed(3)} s`;
    if (ns >= 1e6) return `${(ns / 1e6).toFixed(2)} ms`;
    if (ns >= 1e3) return `${(ns / 1e3).toFixed(1)} µs`;
    return `${Math.round(ns)} ns`;
  }

  function formatMsExact(ns) {
    return `${(ns / 1e6).toFixed(2)} ms`;
  }

  function computeCommLayout(topology) {
    const links = Array.isArray(topology.links) ? topology.links : [];
    const switches = Array.isArray(topology.switches) ? topology.switches.map(Number) : [];
    const switchSet = new Set(switches);
    const nodeGroups = Array.isArray(topology.nodes) ? topology.nodes : [];

    const nvSwitches = [];
    const leafSwitches = [];
    const spineSwitches = [];
    for (const sw of switches) {
      const adj = links.filter((l) => Number(l.src) === sw || Number(l.dst) === sw);
      const hasNv = adj.some((l) => l.link_class === "nvlink");
      const touchesGpu = adj.some((l) => {
        const other = Number(l.src) === sw ? Number(l.dst) : Number(l.src);
        return !switchSet.has(other);
      });
      if (hasNv) nvSwitches.push(sw);
      else if (touchesGpu) leafSwitches.push(sw);
      else spineSwitches.push(sw);
    }

    const gpuGap = 72;
    const nodePad = 32;
    const nodeGap = 52;
    const marginX = 44;
    let curX = marginX;
    const pos = new Map();
    const nodeBoxes = [];

    const ySpine = 44;
    const yLeaf = spineSwitches.length ? 132 : 58;
    const yNv = nvSwitches.length ? (leafSwitches.length ? 222 : 132) : yLeaf;
    const yGpu = (nvSwitches.length || leafSwitches.length || spineSwitches.length) ? (yNv + 100) : 96;
    const svgH = yGpu + 62;

    for (const grp of nodeGroups) {
      const gpus = grp.gpus || [];
      const startX = curX;
      gpus.forEach((gid, idx) => {
        pos.set(Number(gid), { x: curX + nodePad + idx * gpuGap, y: yGpu });
      });
      const width = Math.max(1, gpus.length - 1) * gpuGap + nodePad * 2;
      nodeBoxes.push({ nodeIdx: grp.node_idx, x: startX - 10, y: yGpu - 28, w: width + 20, h: 72 });
      curX += width + nodeGap;
    }
    const naturalW = curX - nodeGap + marginX;
    const svgW = Math.max(460, naturalW);

    function placeRow(ids, y) {
      if (!ids.length) return;
      const placed = ids.map((id, i) => {
        const nbrXs = [];
        for (const l of links) {
          const s = Number(l.src), d = Number(l.dst);
          if (s === id && pos.has(d)) nbrXs.push(pos.get(d).x);
          else if (d === id && pos.has(s)) nbrXs.push(pos.get(s).x);
        }
        const avg = nbrXs.length ? nbrXs.reduce((a, b) => a + b, 0) / nbrXs.length : ((i + 1) * svgW) / (ids.length + 1);
        return { id, x: avg };
      });
      placed.sort((a, b) => a.x - b.x || a.id - b.id);
      const minGap = 104;
      for (let i = 1; i < placed.length; i++) {
        if (placed[i].x - placed[i - 1].x < minGap) {
          const mid = (placed[i].x + placed[i - 1].x) / 2;
          placed[i - 1].x = mid - minGap / 2;
          placed[i].x = mid + minGap / 2;
        }
      }
      for (const p of placed) {
        pos.set(p.id, { x: Math.max(50, Math.min(svgW - 50, p.x)), y });
      }
    }

    placeRow(nvSwitches, yNv);
    placeRow(leafSwitches, yLeaf);
    placeRow(spineSwitches, ySpine);

    return {
      svgW,
      svgH,
      pos,
      nodeBoxes,
      switches,
      switchSet,
      nvSwitches,
      leafSwitches,
      spineSwitches,
      links,
      gpus: topology.gpus || [],
    };
  }

  async function loadCommTimeline(runId, opts = {}) {
    stopCommPlayback();
    const box = $("#detail-comm-viz");
    if (!box) return;
    box.classList.remove("hidden");
    box.innerHTML = `<div class="muted" style="padding:12px 4px">正在加载通信拓扑时序数据...</div>`;

    const params = new URLSearchParams();
    params.set("bins", String(opts.bins || 240));
    if (opts.startNs != null) params.set("start_ns", String(Math.round(opts.startNs)));
    if (opts.endNs != null) params.set("end_ns", String(Math.round(opts.endNs)));

    const data = await api(`/api/runs/${encodeURIComponent(runId)}/comm-timeline?${params.toString()}`);
    if (state.selectedRunId !== runId) return; // user switched run while loading

    if (!data || !data.available || !Array.isArray(data.frames) || data.frames.length === 0) {
      box.innerHTML = `<div class="muted">${escapeHtml(data?.reason || "暂无通信时序数据。")}</div>`;
      return;
    }

    const cv = state.commViz;
    cv.runId = runId;
    cv.data = data;
    cv.layout = computeCommLayout(data.topology);
    cv.commFilter = opts.keepFilter ? cv.commFilter : "ALL";
    cv.selectedFlowKey = null;
    cv.windowRangeNs = data.window_range_ns;

    // Pick initial frame: targetTs if specified, else first frame with activity
    let initIdx = 0;
    if (opts.focusNs != null) {
      initIdx = data.frames.findIndex((f) => f.t_end_ns >= opts.focusNs);
      if (initIdx < 0) initIdx = data.frames.length - 1;
    } else {
      const firstActive = data.frames.findIndex((f) => f.links.length > 0 || f.flows.length > 0);
      initIdx = firstActive >= 0 ? firstActive : 0;
    }
    cv.frameIdx = initIdx;

    renderCommVizShell();
    renderCommFrame(cv.frameIdx);
  }

  function renderCommVizShell() {
    const box = $("#detail-comm-viz");
    const cv = state.commViz;
    const data = cv.data;
    if (!box || !data) return;

    const sum = data.summary || {};
    const commTypes = Object.keys(sum.by_comm_type || {});
    const filterOpts = ["ALL", ...commTypes];
    const isZoomed = data.window_range_ns[0] > data.full_range_ns[0] || data.window_range_ns[1] < data.full_range_ns[1];

    const faultJumpHtml = (data.fault_events || []).slice(0, 6).map((fe, idx) => {
      const actLabel = fe.action === "inject" ? "⚡ 故障注入" : "✓ 故障恢复";
      return `<button class="btn btn-secondary btn-sm" data-fault-jump="${idx}" title="${escapeHtml(`${fe.fault_id}: ${fe.kind} (${fe.src}↔${fe.dst})`)}">${actLabel} ${escapeHtml(fe.fault_id)} (${formatMsExact(fe.time_ns)})</button>`;
    }).join("");

    const summaryChips = [
      `<span class="comm-viz-chip">总流数 <strong>${(sum.total_flows || 0).toLocaleString()}</strong></span>`,
      `<span class="comm-viz-chip">总通信量 <strong>${formatBytes(sum.total_flow_bytes || 0)}</strong></span>`,
      `<span class="comm-viz-chip">峰值总带宽 <strong>${(sum.peak_total_gbps || 0).toFixed(1)} Gbps</strong></span>`,
      `<span class="comm-viz-chip">时间精度 <strong>${formatNs(data.bin_ns)}/帧</strong></span>`,
      ...Object.entries(sum.by_comm_type || {}).map(([ct, info]) =>
        `<span class="comm-viz-chip">${escapeHtml(ct)}: <strong>${formatBytes(info.bytes)}</strong> (${info.flows.toLocaleString()} 流)</span>`
      ),
    ].join("");

    box.innerHTML = `
      <div class="comm-viz-head">
        <h4>
          通信拓扑时序回放
          <span class="pill pill-muted">${data.topology.gpus.length} GPU · ${data.topology.switches.length} 交换机 · ${data.topology.links.length} 链路</span>
        </h4>
        <div class="actions">
          <div class="topo-legend">
            <span class="legend-item"><i class="lg-dot lg-nvlink"></i>NVLink / TP</span>
            <span class="legend-item"><i class="lg-dot lg-rdma"></i>RDMA / DP·EP</span>
            <span class="legend-item"><i class="lg-dot lg-supernode"></i>Supernode / PP</span>
            <span class="legend-item"><i class="lg-dot lg-fault"></i>活动故障</span>
          </div>
        </div>
      </div>

      <div class="comm-viz-summary">${summaryChips}</div>

      <div class="comm-viz-controls">
        <button id="comm-btn-play" class="btn btn-primary btn-sm">▶ 播放</button>
        <button id="comm-btn-prev" class="btn btn-secondary btn-sm" title="上一帧">◀</button>
        <button id="comm-btn-next" class="btn btn-secondary btn-sm" title="下一帧">▶</button>
        <select id="comm-speed" title="播放速度">
          <option value="420" ${cv.speedMs === 420 ? "selected" : ""}>0.5×</option>
          <option value="180" ${cv.speedMs === 180 ? "selected" : ""}>1×</option>
          <option value="85" ${cv.speedMs === 85 ? "selected" : ""}>2×</option>
          <option value="35" ${cv.speedMs === 35 ? "selected" : ""}>4×</option>
        </select>
        <select id="comm-filter" title="按通信类型过滤">
          ${filterOpts.map((opt) => `<option value="${escapeHtml(opt)}" ${cv.commFilter === opt ? "selected" : ""}>${opt === "ALL" ? "通信类型：全部" : `仅看 ${escapeHtml(opt)}`}</option>`).join("")}
        </select>
        <span id="comm-time-label" class="comm-viz-time"></span>
        <button id="comm-btn-zoom-in" class="btn btn-secondary btn-sm" title="放大当前时间附近 4 倍分辨率">放大区间 (×4)</button>
        ${isZoomed ? '<button id="comm-btn-zoom-reset" class="btn btn-secondary btn-sm">重置全时段</button>' : ""}
        ${faultJumpHtml}
      </div>

      <div class="comm-spark-wrap" id="comm-spark-wrap" title="点击或拖动时间轴查看任意时刻的链路通信状态">
        <div id="comm-spark-svg"></div>
        <input id="comm-scrubber" class="comm-scrubber" type="range" min="0" max="${Math.max(0, data.frames.length - 1)}" value="${cv.frameIdx}" />
      </div>

      <div class="comm-viz-stage">
        <div id="comm-topo-svg"></div>
        <div id="comm-hover-bar" class="topo-hover-bar">悬停链路查看当前帧带宽与字节数；点击下方通信事件行可在拓扑中高亮其完整转发路径</div>
      </div>

      <div class="comm-events-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>通信类型</th>
              <th>源 → 目的</th>
              <th>转发路径 (节点/交换机)</th>
              <th>网络层级</th>
              <th>流数</th>
              <th>数据量</th>
              <th>平均 FCT</th>
              <th>最大 Slowdown</th>
            </tr>
          </thead>
          <tbody id="comm-events-body"></tbody>
        </table>
      </div>
    `;

    // Build static traffic sparkline SVG
    renderCommSparkline();

    // Wire playback & scrubber controls
    $("#comm-btn-play").addEventListener("click", () => {
      if (cv.playing) {
        stopCommPlayback();
      } else {
        if (cv.frameIdx >= cv.data.frames.length - 1) cv.frameIdx = 0;
        cv.playing = true;
        $("#comm-btn-play").textContent = "⏸ 暂停";
        cv.timer = setInterval(() => {
          if (!cv.data || cv.frameIdx >= cv.data.frames.length - 1) {
            stopCommPlayback();
            return;
          }
          cv.frameIdx += 1;
          renderCommFrame(cv.frameIdx);
        }, cv.speedMs);
      }
    });

    $("#comm-btn-prev").addEventListener("click", () => {
      stopCommPlayback();
      cv.frameIdx = Math.max(0, cv.frameIdx - 1);
      renderCommFrame(cv.frameIdx);
    });
    $("#comm-btn-next").addEventListener("click", () => {
      stopCommPlayback();
      cv.frameIdx = Math.min(cv.data.frames.length - 1, cv.frameIdx + 1);
      renderCommFrame(cv.frameIdx);
    });
    $("#comm-speed").addEventListener("change", (e) => {
      cv.speedMs = Number(e.target.value) || 180;
      if (cv.playing) {
        stopCommPlayback();
        $("#comm-btn-play").click();
      }
    });
    $("#comm-filter").addEventListener("change", (e) => {
      cv.commFilter = e.target.value;
      cv.selectedFlowKey = null;
      renderCommFrame(cv.frameIdx);
    });
    $("#comm-scrubber").addEventListener("input", (e) => {
      stopCommPlayback();
      cv.frameIdx = Number(e.target.value) || 0;
      renderCommFrame(cv.frameIdx);
    });

    // Click anywhere on sparkline to jump to that bin
    const sparkWrap = $("#comm-spark-wrap");
    sparkWrap.addEventListener("click", (ev) => {
      if (ev.target.id === "comm-scrubber") return;
      const rect = sparkWrap.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      stopCommPlayback();
      cv.frameIdx = Math.round(frac * (cv.data.frames.length - 1));
      renderCommFrame(cv.frameIdx);
    });

    // Zoom in / reset
    $("#comm-btn-zoom-in").addEventListener("click", () => {
      const f = cv.data.frames[cv.frameIdx];
      if (!f) return;
      const mid = Math.round((f.t_ns + f.t_end_ns) / 2);
      const curSpan = cv.data.window_range_ns[1] - cv.data.window_range_ns[0];
      const half = Math.max(200_000, Math.round(curSpan / 8));
      loadCommTimeline(cv.runId, {
        startNs: Math.max(cv.data.full_range_ns[0], mid - half),
        endNs: Math.min(cv.data.full_range_ns[1], mid + half),
        focusNs: mid,
        keepFilter: true,
      });
    });
    const resetBtn = $("#comm-btn-zoom-reset");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        loadCommTimeline(cv.runId, { keepFilter: true });
      });
    }

    // Fault quick-jump buttons
    box.querySelectorAll("[data-fault-jump]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopCommPlayback();
        const fe = (cv.data.fault_events || [])[Number(btn.dataset.faultJump)];
        if (!fe) return;
        const [w0, w1] = cv.data.window_range_ns;
        if (fe.time_ns < w0 || fe.time_ns > w1) {
          loadCommTimeline(cv.runId, { focusNs: fe.time_ns, keepFilter: true });
          return;
        }
        let idx = cv.data.frames.findIndex((f) => f.t_end_ns >= fe.time_ns);
        if (idx < 0) idx = cv.data.frames.length - 1;
        cv.frameIdx = idx;
        renderCommFrame(idx);
      });
    });
  }

  function renderCommSparkline() {
    const cv = state.commViz;
    const data = cv.data;
    const wrap = $("#comm-spark-svg");
    if (!wrap || !data) return;

    const frames = data.frames;
    const n = frames.length;
    const W = 1000;
    const H = 64;
    const maxG = Math.max(1, data.summary?.peak_total_gbps || 1);
    const barW = Math.max(1.5, W / Math.max(1, n));

    const parts = [];
    // Fault shaded spans
    const [w0, w1] = data.window_range_ns;
    const span = Math.max(1, w1 - w0);
    const openFaults = new Map();
    const faultSpans = [];
    for (const fe of data.fault_events || []) {
      const k = `${fe.fault_id}:${fe.src}-${fe.dst}`;
      if (fe.action === "inject") openFaults.set(k, fe.time_ns);
      else if (fe.action === "recover" && openFaults.has(k)) {
        faultSpans.push([openFaults.get(k), fe.time_ns]);
        openFaults.delete(k);
      }
    }
    for (const t0 of openFaults.values()) faultSpans.push([t0, w1]);
    for (const [fs, fe] of faultSpans) {
      if (fe < w0 || fs > w1) continue;
      const x1 = Math.max(0, ((fs - w0) / span) * W);
      const x2 = Math.min(W, ((fe - w0) / span) * W);
      parts.push(`<rect x="${x1.toFixed(1)}" y="0" width="${Math.max(2, x2 - x1).toFixed(1)}" height="${H}" fill="rgba(231, 76, 60, 0.22)" />`);
    }

    // Traffic bars
    for (let i = 0; i < n; i++) {
      const g = frames[i].total_gbps || 0;
      if (g <= 0) continue;
      const h = Math.max(2, (g / maxG) * (H - 8));
      const x = (i / Math.max(1, n)) * W;
      const hasFault = (frames[i].active_faults || []).length > 0;
      const fill = hasFault ? "#f59e0b" : "#4f8cff";
      parts.push(`<rect x="${x.toFixed(1)}" y="${(H - h).toFixed(1)}" width="${Math.max(1, barW - 0.6).toFixed(1)}" height="${h.toFixed(1)}" fill="${fill}" opacity="0.82" />`);
    }

    // Fault event markers
    for (const fe of data.fault_events || []) {
      if (fe.time_ns < w0 || fe.time_ns > w1) continue;
      const x = ((fe.time_ns - w0) / span) * W;
      const col = fe.action === "inject" ? "#e74c3c" : "#2ecc71";
      parts.push(`<line x1="${x.toFixed(1)}" y1="0" x2="${x.toFixed(1)}" y2="${H}" stroke="${col}" stroke-width="2" stroke-dasharray="3 2" />`);
    }

    // Playhead cursor
    parts.push(`<line id="comm-spark-cursor" x1="0" y1="0" x2="0" y2="${H}" stroke="#fbbf24" stroke-width="2.5" />`);
    // Axis labels
    parts.push(
      `<text x="4" y="11" fill="var(--muted)" font-size="10">${formatMsExact(w0)}</text>`,
      `<text x="${W - 4}" y="11" text-anchor="end" fill="var(--muted)" font-size="10">${formatMsExact(w1)} (峰值 ${maxG.toFixed(0)} Gbps)</text>`
    );

    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">${parts.join("")}</svg>`;
  }

  function renderCommFrame(idx) {
    const cv = state.commViz;
    const data = cv.data;
    const layout = cv.layout;
    if (!data || !layout) return;

    const frame = data.frames[idx];
    if (!frame) return;

    // Update scrubber & playhead cursor & time label
    const scrubber = $("#comm-scrubber");
    if (scrubber) scrubber.value = String(idx);
    const cursor = $("#comm-spark-cursor");
    if (cursor) {
      const cx = ((idx + 0.5) / Math.max(1, data.frames.length)) * 1000;
      cursor.setAttribute("x1", cx.toFixed(1));
      cursor.setAttribute("x2", cx.toFixed(1));
    }
    const timeLbl = $("#comm-time-label");
    if (timeLbl) {
      const faultBadge = frame.active_faults.length
        ? ` · ⚡ 故障生效 (${frame.active_faults.map((f) => f.fault_id).join(",")})`
        : "";
      timeLbl.textContent = `${formatMsExact(frame.t_ns)} ~ ${formatMsExact(frame.t_end_ns)} · 总吞吐 ${frame.total_gbps.toFixed(1)} Gbps · 帧 ${idx + 1}/${data.frames.length}${faultBadge}`;
    }

    // Filter flows by commFilter
    const allFlows = frame.flows || [];
    const visFlows = cv.commFilter === "ALL"
      ? allFlows
      : allFlows.filter((fl) => fl.comm_type === cv.commFilter);

    // Collect edges on selected flow path (if user clicked a flow row)
    const highlightedEdges = new Set();
    const highlightedNodes = new Set();
    if (cv.selectedFlowKey) {
      const selFlow = visFlows.find((fl) => `${fl.src}->${fl.dst}` === cv.selectedFlowKey);
      if (selFlow) {
        highlightedNodes.add(selFlow.src);
        highlightedNodes.add(selFlow.dst);
        for (const path of selFlow.paths || []) {
          for (let i = 0; i < path.length - 1; i++) {
            const a = Math.min(path[i], path[i + 1]);
            const b = Math.max(path[i], path[i + 1]);
            highlightedEdges.add(`${a}-${b}`);
            highlightedNodes.add(path[i]);
            highlightedNodes.add(path[i + 1]);
          }
        }
      }
    }

    // Collect edges belonging to visible flows when filtered
    const filterEdges = new Set();
    if (cv.commFilter !== "ALL") {
      for (const fl of visFlows) {
        for (const path of fl.paths || []) {
          for (let i = 0; i < path.length - 1; i++) {
            const a = Math.min(path[i], path[i + 1]);
            const b = Math.max(path[i], path[i + 1]);
            filterEdges.add(`${a}-${b}`);
          }
        }
      }
    }

    // Map linkIdx -> traffic stats
    const linkTraffic = new Map();
    for (const row of frame.links || []) {
      linkTraffic.set(row[0], {
        fwdGbps: row[1],
        revGbps: row[2],
        fwdBytes: row[3],
        revBytes: row[4],
        utilPct: row[5],
      });
    }

    // Map undirected edge -> active fault
    const activeFaultEdgeMap = new Map();
    for (const af of frame.active_faults || []) {
      const k = `${Math.min(af.src, af.dst)}-${Math.max(af.src, af.dst)}`;
      activeFaultEdgeMap.set(k, af);
    }

    // Track active endpoints to light up GPUs/switches
    const activeNodes = new Set();
    const maxLinkRef = Math.max(10, data.summary?.max_link_gbps || 100);

    const tierColor = (cls) => {
      if (cls === "nvlink") return "#2ecc71";
      if (cls === "supernode") return "#a78bfa";
      if (cls === "rdma") return "#4f8cff";
      return "#94a3b8";
    };

    const loadColor = (utilPct, cls) => {
      if (utilPct >= 75) return "#ef4444";
      if (utilPct >= 40) return "#f59e0b";
      return tierColor(cls);
    };

    const { svgW, svgH, pos, nodeBoxes, switches, switchSet, nvSwitches, spineSwitches, links, gpus } = layout;
    const svgParts = [];

    // Node boxes
    for (const nb of nodeBoxes) {
      svgParts.push(
        `<rect x="${nb.x}" y="${nb.y}" width="${nb.w}" height="${nb.h}" rx="8" fill="var(--row-hover)" stroke="var(--border)" stroke-dasharray="4 3" />`,
        `<text x="${nb.x + 8}" y="${nb.y + nb.h - 6}" fill="var(--muted)" font-size="11">节点 ${nb.nodeIdx}</text>`
      );
    }

    // Physical links with dynamic traffic & fault overlays
    links.forEach((lk, lidx) => {
      const s = Number(lk.src), d = Number(lk.dst);
      const ps = pos.get(s), pd = pos.get(d);
      if (!ps || !pd) return;
      const edgeKey = `${Math.min(s, d)}-${Math.max(s, d)}`;
      const tr = linkTraffic.get(lidx);
      const af = activeFaultEdgeMap.get(edgeKey);
      const isHi = highlightedEdges.has(edgeKey);
      const dimmedByFilter = cv.commFilter !== "ALL" && !filterEdges.has(edgeKey) && !af;

      const totalG = tr ? (tr.fwdGbps + tr.revGbps) : 0;
      const maxDirG = tr ? Math.max(tr.fwdGbps, tr.revGbps) : 0;
      const utilPct = tr ? tr.utilPct : 0;
      const isActive = totalG > 0.01 && !dimmedByFilter;
      if (isActive) {
        activeNodes.add(s);
        activeNodes.add(d);
      }

      const baseStroke = af ? "#e74c3c" : isHi ? "#fbbf24" : isActive ? loadColor(utilPct, lk.link_class) : tierColor(lk.link_class);
      const width = af ? 3.2 : isHi ? 4.8 : isActive ? (2.0 + Math.min(4.5, (maxDirG / maxLinkRef) * 4.5)) : 1.3;
      const opacity = dimmedByFilter ? 0.14 : (af || isHi || isActive) ? 0.95 : 0.28;

      const tipParts = [
        `链路 ${s} ↔ ${d} [${lk.link_class || "link"} · ${lk.bandwidth_gbps}G]`,
        tr ? `正向 ${s}→${d}: ${tr.fwdGbps.toFixed(2)} Gbps (${formatBytes(tr.fwdBytes)})` : `正向: 0 Gbps`,
        tr ? `反向 ${d}→${s}: ${tr.revGbps.toFixed(2)} Gbps (${formatBytes(tr.revBytes)})` : `反向: 0 Gbps`,
        tr ? `峰值利用率: ${utilPct.toFixed(1)}%` : `空闲`,
      ];
      if (af) tipParts.push(`⚡ 活动故障: ${af.fault_id} (${af.kind}${af.param1 && af.param1 !== "0" ? " " + af.param1 : ""})`);
      const tip = tipParts.join(" · ");

      const isCurved = !switchSet.has(s) && !switchSet.has(d) && ps.y === pd.y;
      const mx = (ps.x + pd.x) / 2;
      const my = isCurved ? (ps.y - 30) : (ps.y + pd.y) / 2;
      const geomAttr = isCurved
        ? `d="M ${ps.x} ${ps.y} Q ${mx} ${my} ${pd.x} ${pd.y}"`
        : `x1="${ps.x}" y1="${ps.y}" x2="${pd.x}" y2="${pd.y}"`;
      const tag = isCurved ? "path" : "line";

      const edgeElems = [
        `<title>${escapeHtml(tip)}</title>`,
        `<${tag} class="topo-edge-vis${af ? " comm-link-fault" : ""}" ${geomAttr} fill="none" stroke="${baseStroke}" stroke-width="${width.toFixed(1)}" opacity="${opacity}" ${af ? 'stroke-dasharray="6 4"' : ""} />`,
      ];

      // Animated traffic pulse overlay on active links
      if (isActive && !af) {
        const revDom = tr && tr.revGbps > tr.fwdGbps * 1.15;
        edgeElems.push(
          `<${tag} class="comm-link-flow${revDom ? " rev" : ""}" ${geomAttr} fill="none" stroke="#ffffff" stroke-width="${Math.max(1.2, width * 0.42).toFixed(1)}" stroke-dasharray="5 19" opacity="0.85" />`
        );
      }

      // Hit area
      edgeElems.push(`<${tag} class="topo-edge-hit" ${geomAttr} />`);
      svgParts.push(`<g class="topo-edge-group" data-tip="${escapeHtml(tip)}">${edgeElems.join("")}</g>`);

      // Compact inline throughput or fault pill on link midpoint
      if (af) {
        const label = af.kind === "blackhole" ? "⚡BLACKHOLE" : af.kind === "down" ? "✕DOWN" : `⚡${af.kind.toUpperCase()}`;
        svgParts.push(
          `<rect x="${mx - 34}" y="${my - 9}" width="68" height="17" rx="4" fill="#e74c3c" />`,
          `<text x="${mx}" y="${my + 3}" text-anchor="middle" fill="#ffffff" font-size="9.5" font-weight="700">${escapeHtml(label)}</text>`
        );
      } else if (isActive && totalG >= 0.5) {
        const gLbl = totalG >= 100 ? `${Math.round(totalG)}G` : `${totalG.toFixed(1)}G`;
        const bgCol = isHi ? "#fbbf24" : "var(--surface)";
        const txtCol = isHi ? "#111827" : "var(--text)";
        svgParts.push(
          `<rect x="${mx - 20}" y="${my - 8}" width="40" height="15" rx="4" fill="${bgCol}" stroke="${baseStroke}" stroke-width="1" opacity="0.95" />`,
          `<text x="${mx}" y="${my + 3}" text-anchor="middle" fill="${txtCol}" font-size="9.5" font-weight="600">${gLbl}</text>`
        );
      }
    });

    // Switches
    for (const sw of switches) {
      const p = pos.get(sw);
      if (!p) continue;
      const isNv = nvSwitches.includes(sw);
      const isSpine = spineSwitches.includes(sw);
      const label = isNv ? `NVSw ${sw}` : isSpine ? `Spine ${sw}` : `Leaf ${sw}`;
      const isHi = highlightedNodes.has(sw);
      const isAct = activeNodes.has(sw);
      const border = isHi ? "#fbbf24" : isNv ? "#2ecc71" : "#4f8cff";
      svgParts.push(
        `<rect x="${p.x - 35}" y="${p.y - 13}" width="70" height="26" rx="5" fill="var(--surface)" stroke="${border}" stroke-width="${isHi ? 2.6 : isAct ? 2.0 : 1.2}" opacity="${isAct || isHi ? 1 : 0.65}" />`,
        `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="var(--text)" font-size="11" font-weight="600">${label}</text>`
      );
    }

    // GPUs
    for (const g of gpus) {
      const p = pos.get(Number(g.id));
      if (!p) continue;
      const isHi = highlightedNodes.has(Number(g.id));
      const isAct = activeNodes.has(Number(g.id));
      const stroke = isHi ? "#fbbf24" : isAct ? "#2ecc71" : "var(--accent)";
      if (isAct || isHi) {
        svgParts.push(`<circle cx="${p.x}" cy="${p.y}" r="18" fill="none" stroke="${stroke}" stroke-width="1.5" opacity="0.45" />`);
      }
      svgParts.push(
        `<circle cx="${p.x}" cy="${p.y}" r="14" fill="var(--surface-2)" stroke="${stroke}" stroke-width="${isHi ? 2.6 : isAct ? 2.0 : 1.3}" />`,
        `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="var(--text)" font-size="11" font-weight="600">${g.id}</text>`
      );
    }

    const topoSvgWrap = $("#comm-topo-svg");
    if (topoSvgWrap) {
      topoSvgWrap.innerHTML = `<svg viewBox="0 0 ${svgW} ${svgH}" xmlns="http://www.w3.org/2000/svg">${svgParts.join("")}</svg>`;
      const hoverBar = $("#comm-hover-bar");
      topoSvgWrap.querySelectorAll(".topo-edge-group").forEach((el) => {
        el.addEventListener("mouseenter", () => {
          if (hoverBar) hoverBar.textContent = el.dataset.tip || "";
        });
        el.addEventListener("mouseleave", () => {
          if (hoverBar) hoverBar.textContent = "悬停链路查看当前帧带宽与字节数；点击下方通信事件行可在拓扑中高亮其完整转发路径";
        });
      });
    }

    // Current-frame communication events table
    const tbody = $("#comm-events-body");
    if (tbody) {
      if (visFlows.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" class="muted" style="text-align:center;padding:12px">当前时间窗口内无匹配的端到端通信事件</td></tr>`;
      } else {
        tbody.innerHTML = visFlows.map((fl) => {
          const fkey = `${fl.src}->${fl.dst}`;
          const isSel = cv.selectedFlowKey === fkey;
          const tagCls = fl.comm_type === "TP" ? "comm-tag-tp"
            : fl.comm_type === "PP" ? "comm-tag-pp" : "comm-tag-dp";
          const pathTxt = (fl.paths || []).map((p) => p.join(" → ")).join("  |  ");
          const sdCls = fl.max_slowdown >= 2.0 ? "comm-slowdown-high" : "";
          return `<tr class="comm-flow-row${isSel ? " selected" : ""}" data-fkey="${escapeHtml(fkey)}">
            <td><span class="comm-tag ${tagCls}">${escapeHtml(fl.comm_type)}</span></td>
            <td><strong>GPU ${fl.src} → GPU ${fl.dst}</strong></td>
            <td><code>${escapeHtml(pathTxt)}</code></td>
            <td>${escapeHtml(fl.tier)}</td>
            <td>${fl.count.toLocaleString()}</td>
            <td>${formatBytes(fl.bytes)}</td>
            <td>${formatNs(fl.avg_fct_ns)}</td>
            <td class="${sdCls}">${fl.max_slowdown.toFixed(2)}×</td>
          </tr>`;
        }).join("");
        tbody.querySelectorAll(".comm-flow-row").forEach((tr) => {
          tr.addEventListener("click", () => {
            const k = tr.dataset.fkey;
            cv.selectedFlowKey = cv.selectedFlowKey === k ? null : k;
            renderCommFrame(cv.frameIdx);
          });
        });
      }
    }
  }

  function startLogStream(runId) {
    if (state.logEventSource) {
      state.logEventSource.close();
      state.logEventSource = null;
    }
    state.logBuffer = "";
    $("#log-output").textContent = "";
    const stream = $("#log-stream-select").value || "stdout";
    const es = new EventSource(`/api/runs/${encodeURIComponent(runId)}/log?stream=${encodeURIComponent(stream)}`);
    state.logEventSource = es;

    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        state.logBuffer += msg.text;
        renderLogBuffer();
      } catch {}
    };
    es.addEventListener("done", () => {
      es.close();
      refreshRuns();
    });
    es.onerror = () => {
      es.close();
    };
  }

  function renderLogBuffer() {
    const q = ($("#log-filter").value || "").toLowerCase();
    const out = $("#log-output");
    const wasEmpty = out.textContent.length === 0;
    const atBottom = wasEmpty || (out.scrollHeight - out.scrollTop - out.clientHeight) <= 24;
    if (!q) {
      out.textContent = state.logBuffer;
    } else {
      out.textContent = state.logBuffer.split("\n").filter((l) => l.toLowerCase().includes(q)).join("\n");
    }
    if (atBottom) {
      out.scrollTop = out.scrollHeight;
    }
  }

  function syncAllViews() {
    $("#run-name").value = state.spec.name || "";
    renderCluster();
    renderNetwork();
    renderFaults();
    renderCliFlags();
    renderWorkload();
    refreshPreview();
    saveDraft();
    scheduleValidation();
  }

  // --- Wire Events & Boot ---
  function bindStaticControls() {
    $("#template-select").addEventListener("change", async (e) => {
      const name = e.target.value;
      if (!name) return;
      if (name === "__default_16gpu__") {
        state.spec = await api("/api/defaults");
        syncAllViews();
        saveDraft();
        return;
      }
      const data = await api(`/api/catalog/clusters/${encodeURIComponent(name)}`);
      state.stashedCollectiveLinks = null;
      if (!data.ns3 || !Array.isArray(data.ns3.links)) {
        data.ns3 = buildDefaultNs3ForCluster(data);
      }
      state.spec.cluster = data;
      state.spec.cluster_ref = `configs/cluster/${name}`;
      if (!state.spec.cli.network_backend) state.spec.cli.network_backend = "ns3";
      syncBackendSpecificFields(state.spec.cli.network_backend);
      if (data.ns3 && data.ns3.fault_injection && typeof data.ns3.fault_injection === "object") {
        state.spec.fault = { mode: "inline", path: null, config: data.ns3.fault_injection };
      }
      syncAllViews();
      saveDraft();
    });

    $("#run-name").addEventListener("input", (e) => {
      state.spec.name = e.target.value;
      saveDraft();
    });

    $("#max-concurrent").addEventListener("change", async (e) => {
      const val = Math.max(1, parseInt(e.target.value, 10) || 8);
      const res = await api("/api/settings", { method: "PUT", body: JSON.stringify({ max_concurrent: val }) });
      e.target.value = res.max_concurrent;
    });

    $("#cluster-link-bw").addEventListener("change", (e) => {
      const parts = e.target.value.split(",").map((x) => parseFloat(x.trim())).filter((x) => !Number.isNaN(x));
      if (parts.length) state.spec.cluster.link_bw = parts;
      else delete state.spec.cluster.link_bw;
      onSpecMutated();
    });
    $("#cluster-link-lat").addEventListener("change", (e) => {
      const parts = e.target.value.split(",").map((x) => parseFloat(x.trim())).filter((x) => !Number.isNaN(x));
      if (parts.length) state.spec.cluster.link_latency = parts;
      else delete state.spec.cluster.link_latency;
      onSpecMutated();
    });

    $("#btn-add-node").addEventListener("click", () => {
      state.spec.cluster.nodes.push({
        num_instances: 1,
        instances: [{
          model_name: state.catalog.models[0]?.id || "meta-llama/Llama-3.1-8B",
          hardware: state.catalog.hardware[0]?.name || "RTXPRO6000",
          num_npus: 1, tp_size: 1, pp_size: 1, ep_size: 1,
        }],
      });
      renderCluster();
      onSpecMutated();
    });

    $("#btn-copy-inst-all").addEventListener("click", () => {
      const src = state.spec.cluster.nodes?.[0]?.instances?.[0];
      if (!src) return;
      state.spec.cluster.nodes.forEach((n) => {
        n.instances = [JSON.parse(JSON.stringify(src))];
        n.num_instances = 1;
      });
      renderCluster();
      onSpecMutated();
    });

    // Network controls
    $("#network-backend").addEventListener("change", (e) => {
      state.spec.cli.network_backend = e.target.value;
      syncBackendSpecificFields(e.target.value);
      renderNetwork();
      onSpecMutated();
    });
    $("#ns3-cc-mode").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      ns3.config = ns3.config || {};
      if (e.target.value === "") delete ns3.config.CC_MODE;
      else ns3.config.CC_MODE = Number(e.target.value);
      onSpecMutated();
    });
    $("#ns3-headroom").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      ns3.config = ns3.config || {};
      if (e.target.value === "") delete ns3.config.HEADROOM_FACTOR;
      else ns3.config.HEADROOM_FACTOR = Number(e.target.value);
      onSpecMutated();
    });
    $("#ns3-enable-trace").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      ns3.config = ns3.config || {};
      if (e.target.value === "") delete ns3.config.ENABLE_TRACE;
      else ns3.config.ENABLE_TRACE = Number(e.target.value);
      onSpecMutated();
    });
    $("#ns3-host-delay").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      if (e.target.value === "") delete ns3.host_dispatch_latency_ns;
      else ns3.host_dispatch_latency_ns = parseInt(e.target.value, 10);
      onSpecMutated();
    });
    $("#ns3-switches").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      const parts = e.target.value.split(",").map((x) => parseInt(x.trim(), 10)).filter((x) => !Number.isNaN(x));
      if (parts.length) ns3.switches = parts;
      else delete ns3.switches;
      renderTopologyGraph();
      onSpecMutated();
    });
    $("#ns3-max-subflows").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      if (e.target.value === "") delete ns3.max_subflows;
      else ns3.max_subflows = parseInt(e.target.value, 10);
      onSpecMutated();
    });
    $("#ns3-pxn").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      if (e.target.value === "") delete ns3.pxn;
      else ns3.pxn = e.target.value;
      onSpecMutated();
    });
    $("#ns3-pxn-chunk").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      if (e.target.value === "") delete ns3.pxn_chunk;
      else ns3.pxn_chunk = parseInt(e.target.value, 10);
      onSpecMutated();
    });
    $("#ns3-payload").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      if (e.target.value === "") delete ns3.packet_payload_size;
      else ns3.packet_payload_size = parseInt(e.target.value, 10);
      onSpecMutated();
    });
    $("#ns3-dump-routes").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      if (e.target.value === "") delete ns3.dump_routes;
      else ns3.dump_routes = e.target.value === "true";
      onSpecMutated();
    });
    $("#ns3-html-report").addEventListener("change", (e) => {
      const on = e.target.value === "true";
      state.spec.ns3_html_report = on;
      const ns3 = ensureNs3();
      ns3.config = ns3.config || {};
      if (on) {
        state.spec.cli.keep_inputs = true;
        ns3.config.ENABLE_NETWORK_MONITOR = 1;
        ns3.dump_routes = true;
      }
      renderNetwork();
      renderCliFlags();
      onSpecMutated();
    });
    $("#btn-autogen-topo").addEventListener("click", () => {
      state.spec.cluster.ns3 = buildDefaultNs3ForCluster(state.spec.cluster);
      renderNetwork();
      onSpecMutated();
    });
    $("#btn-add-link").addEventListener("click", () => {
      const ns3 = ensureNs3();
      if (!Array.isArray(ns3.links)) ns3.links = [];
      ns3.links.push({ src: 0, dst: 1, bandwidth_gbps: 200, latency_ns: 500, link_class: "rdma" });
      renderNetwork();
      onSpecMutated();
    });

    // Fault controls
    const syncFaultMeta = (ev) => {
      const f = state.spec.fault;
      const prevMode = f.mode;
      f.mode = $("#fault-mode").value;
      f.config = f.config || { faults: [] };
      if (ev && ev.target && ev.target.id === "fault-mode" && prevMode === "none" && f.mode !== "none") {
        // Switching from none -> inline/file automatically enables fault injection
        f.config.enabled = true;
        $("#fault-enabled").value = "true";
      } else {
        f.config.enabled = $("#fault-enabled").value === "true";
      }
      f.config.on_partition = $("#fault-on-partition").value;
      f.config.allow_cross_tier_fallback = $("#fault-fallback").value === "true";
      const seed = $("#fault-seed").value.trim();
      if (seed) f.config.seed = parseInt(seed, 10); else delete f.config.seed;
      const maxEv = $("#fault-max-events").value.trim();
      if (maxEv) f.config.max_events = parseInt(maxEv, 10); else delete f.config.max_events;
      const rtoT = $("#fault-rto-timeout").value.trim();
      const rtoR = $("#fault-rto-retry").value.trim();
      if (rtoT || rtoR) {
        f.config.rto = {};
        if (rtoT) f.config.rto.ib_timeout = parseInt(rtoT, 10);
        if (rtoR) f.config.rto.ib_retry_cnt = parseInt(rtoR, 10);
      } else {
        delete f.config.rto;
      }
      onSpecMutated();
    };
    ["#fault-mode", "#fault-enabled", "#fault-on-partition", "#fault-seed", "#fault-max-events", "#fault-fallback", "#fault-rto-timeout", "#fault-rto-retry"].forEach((id) => {
      $(id).addEventListener("change", syncFaultMeta);
    });
    $("#btn-add-fault-rule").addEventListener("click", () => {
      if (state.spec.fault.mode === "none") state.spec.fault.mode = "inline";
      state.spec.fault.config = state.spec.fault.config || { on_partition: "error", faults: [] };
      state.spec.fault.config.enabled = true;
      state.spec.fault.config.faults = state.spec.fault.config.faults || [];
      const n = state.spec.fault.config.faults.length;
      state.spec.fault.config.faults.push({
        id: `fault_${n}`,
        enabled: true,
        target: { link: [18, 20], direction: "both" },
        effect: { type: "bandwidth", bandwidth_gbps: 100 },
        schedule: { mode: "window", start_ns: 10000000, duration_ns: 5000000 },
      });
      state.activeFaultIdx = n;
      renderFaults();
      onSpecMutated();
    });

    // CLI & Workload
    $("#cli-search").addEventListener("input", renderCliFlags);
    $("#btn-reset-cli").addEventListener("click", () => {
      const bk = state.spec.cli.network_backend || "ns3";
      state.spec.cli = { network_backend: bk, keep_inputs: true };
      renderCliFlags();
      onSpecMutated();
    });
    $("#workload-select").addEventListener("change", (e) => {
      state.spec.workload.dataset = e.target.value;
      renderWorkload();
      onSpecMutated();
    });
    $("#workload-num-reqs").addEventListener("change", (e) => {
      state.spec.workload.num_reqs = Math.max(0, parseInt(e.target.value, 10) || 0);
      onSpecMutated();
    });
    ["#monitor-enabled", "#monitor-max-rss", "#monitor-min-avail", "#monitor-timeout"].forEach((id) => {
      $(id).addEventListener("change", () => {
        state.spec.monitor = {
          enabled: $("#monitor-enabled").value === "true",
          max_rss_gib: Number($("#monitor-max-rss").value) || 48,
          min_available_gib: Number($("#monitor-min-avail").value) || 16,
          timeout_s: Number($("#monitor-timeout").value) || 7200,
        };
        onSpecMutated();
      });
    });

    // Import / Export / Save (to webui_runs/saved/)
    $("#btn-import-json").addEventListener("click", () => $("#file-import").click());
    $("#file-import").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const obj = JSON.parse(await file.text());
        if (obj.spec_version && obj.cluster) {
          state.spec = obj;
        } else {
          state.spec.cluster = obj;
        }
        syncAllViews();
      } catch (err) {
        alert(`JSON 格式错误：${err.message}`);
      }
      e.target.value = "";
    });

    $("#btn-save-run").addEventListener("click", async () => {
      const defaultName = (state.spec.name || "config").replace(/[^A-Za-z0-9._-]/g, "_") + ".json";
      const name = prompt("保存配置快照到 webui_runs/saved/，文件名：", defaultName);
      if (!name) return;
      try {
        const res = await api("/api/saved", {
          method: "POST",
          body: JSON.stringify({ name, content: state.spec, overwrite: false }),
        });
        alert(`已保存到 ${res.path}`);
      } catch (err) {
        if (err.status === 409 && confirm(`文件 ${name} 已存在，是否覆盖？`)) {
          const res = await api("/api/saved", {
            method: "POST",
            body: JSON.stringify({ name, content: state.spec, overwrite: true }),
          });
          alert(`已保存到 ${res.path}`);
        } else {
          alert(err.message);
        }
      }
    });

    $("#btn-load-saved").addEventListener("click", async () => {
      const list = await api("/api/saved");
      const box = $("#saved-list");
      box.innerHTML = list.length === 0 ? `<p class="muted">webui_runs/saved/ 中暂无已保存的配置。</p>` : "";
      list.forEach((item) => {
        const row = document.createElement("div");
        row.className = "card-head";
        row.innerHTML = `<span>${escapeHtml(item.name)} <small class="muted">(${formatBytes(item.size_bytes)})</small></span><button class="btn btn-secondary btn-sm">加载</button>`;
        row.querySelector("button").addEventListener("click", async () => {
          const data = await api(`/api/saved/${encodeURIComponent(item.name)}`);
          if (data.spec_version && data.cluster) state.spec = data;
          else state.spec.cluster = data;
          $("#saved-modal").classList.add("hidden");
          syncAllViews();
        });
        box.appendChild(row);
      });
      $("#saved-modal").classList.remove("hidden");
    });
    $("#btn-close-saved-modal").addEventListener("click", () => $("#saved-modal").classList.add("hidden"));

    $("#btn-export-spec").addEventListener("click", () => {
      downloadFile(`${state.spec.name || "runspec"}.json`, JSON.stringify(state.spec, null, 2));
    });
    $("#btn-export-cluster").addEventListener("click", () => {
      downloadFile(`${state.spec.name || "cluster"}.json`, JSON.stringify(state.spec.cluster, null, 2));
    });
    $("#btn-export-sh").addEventListener("click", async () => {
      const res = await api("/api/command", { method: "POST", body: JSON.stringify(state.spec) });
      downloadFile(`${state.spec.name || "run"}.sh`, res.run_sh, "text/x-shellscript");
    });

    $("#btn-copy-cmd").addEventListener("click", async () => {
      await navigator.clipboard.writeText($("#cmd-preview").textContent);
      alert("命令已复制到剪贴板");
    });
    $("#btn-apply-raw-json").addEventListener("click", () => {
      try {
        state.spec.cluster = JSON.parse($("#raw-cluster-json").value);
        syncAllViews();
      } catch (err) {
        alert(`JSON 格式错误：${err.message}`);
      }
    });

    $("#btn-run").addEventListener("click", async () => {
      const check = await runValidation();
      if (!check.ok) {
        alert("请先修复配置校验错误再启动仿真。");
        return;
      }
      try {
        const res = await api("/api/runs", { method: "POST", body: JSON.stringify(state.spec) });
        $$('.nav-item[data-tab="runs"]')[0].click();
        await refreshRuns();
        await selectRun(res.run_id);
      } catch (err) {
        alert(`提交仿真失败：${err.message}`);
      }
    });

    $("#btn-refresh-runs").addEventListener("click", refreshRuns);
    $("#log-stream-select").addEventListener("change", () => {
      if (state.selectedRunId) startLogStream(state.selectedRunId);
    });
    $("#log-filter").addEventListener("input", renderLogBuffer);
  }

  async function boot() {
    initTabs();
    bindStaticControls();

    const [cliMeta, models, hardware, clusters, workloads, settings] = await Promise.all([
      api("/api/meta/cli"),
      api("/api/catalog/models"),
      api("/api/catalog/hardware"),
      api("/api/catalog/clusters"),
      api("/api/catalog/workloads"),
      api("/api/settings"),
    ]);

    state.cliMeta = cliMeta;
    state.catalog = { models, hardware, clusters, workloads };
    $("#max-concurrent").value = settings.max_concurrent;
    $("#disk-usage").textContent = `webui_runs 占用：${formatBytes(settings.runs_disk_bytes)}`;

    $("#template-select").innerHTML =
      `<option value="">-- 选择配置模板 --</option>` +
      `<option value="__default_16gpu__">双节点 16 卡默认预设（NVLink + RDMA）[ns-3]</option>` +
      clusters.map((c) =>
        `<option value="${escapeHtml(c.name)}">${escapeHtml(c.label || c.name)}</option>`
      ).join("");

    // Restore localStorage draft or load default template
    let restored = false;
    try {
      const saved = localStorage.getItem(DRAFT_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && parsed.cluster) {
          state.spec = parsed;
          restored = true;
        }
      }
    } catch {}

    if (!restored) {
      state.spec = await api("/api/defaults");
    }

    syncAllViews();
    await refreshRuns();

    // Restore last active tab (URL hash takes priority over localStorage)
    let savedTab = (window.location.hash || "").replace(/^#/, "");
    if (!savedTab) {
      try { savedTab = localStorage.getItem(TAB_KEY) || ""; } catch {}
    }
    if (savedTab && $(`.nav-item[data-tab="${savedTab}"]`)) {
      activateTab(savedTab);
    }
    if (savedTab === "runs") {
      let lastRun = "";
      try { lastRun = localStorage.getItem(SELECTED_RUN_KEY) || ""; } catch {}
      if (lastRun) {
        selectRun(lastRun).catch(() => {});
      }
    }

    setInterval(refreshRuns, 5000);
  }

  boot().catch((err) => {
    console.error("WebUI boot failed:", err);
    alert(`WebUI failed to initialize: ${err.message}`);
  });
})();
