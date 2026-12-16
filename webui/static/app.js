/* LLMServingSim WebUI — Single-page Config Studio */
import * as kvPlayback from "./kv-playback.mjs";

(function () {
  "use strict";

  const DRAFT_KEY = "llmsim_webui_draft_v1";
  const TAB_KEY = "llmsim_webui_tab_v1";
  const SELECTED_RUN_KEY = "llmsim_webui_selected_run_v1";
  const ACTIVE_POLL_MS = 15_000;
  const IDLE_POLL_MS = 60_000;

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
    request_routing_policy: "多实例请求路由策略：LOAD（加权最小负载，默认）、SESSION（首轮按负载路由，后续轮次留在同一实例）、RR（轮询）、RAND（随机）、CUSTOM（自定义）。",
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
    block_size: "KV Cache 块大小（单位：token）；留空则自动读取 profile 元数据中的默认值（vLLM 0.35 默认为 64，历史 0.31 为 16）。",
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
    activeTab: "cluster",
    activeRunCount: 0,
    logEventSource: null,
    logBuffer: "",
    validateTimer: null,
    commTrace: {
      runId: null,
      mode: "collectives",
      hasCommTrace: false,
      overview: null,
      layout: null,
      kvRoutes: new Map(),
      filters: { iteration: "", domain: "ALL", commType: "ALL", faultOnly: false, query: "", offset: 0, limit: 400 },
      framesData: null,
      framesRequest: null,
      frameIdx: 0,
      playSpeedMs: 320,
      currentCollId: null,
      detailRequest: null,
      detail: null,
      activeStepKey: "ALL",
      microCursorNs: null,
      selectedSfId: null,
      collPlaying: false,
      collTimer: null,
      stepPlaying: false,
      stepTimer: null,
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
    state.activeTab = tab;
    try { localStorage.setItem(TAB_KEY, tab); } catch {}
    if (window.location.hash !== `#${tab}`) {
      history.replaceState(null, "", `#${tab}`);
    }
    if (tab !== "runs") stopCommPlayback();
    if (tab === "network") renderTopologyGraph();
    if (tab === "faults") renderFaultTopologyGraph();
    if (tab === "preview") refreshPreview();
    if (tab === "profiler") refreshProfilerTab();
    updateTaskPolling({ refreshNow: true });
  }

  function initTabs() {
    $$(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });
  }

  function getHardwareDefaultNpuMem(hwName) {
    const hw = (state.catalog.hardware || []).find((h) => h.name === hwName);
    if (!hw) return null;
    const out = {};
    const src = hw.npu_mem && typeof hw.npu_mem === "object" ? hw.npu_mem : null;
    if (src) {
      if (src.mem_size != null) out.mem_size = src.mem_size;
      if (src.mem_bw != null) out.mem_bw = src.mem_bw;
      if (src.mem_latency != null) out.mem_latency = src.mem_latency;
    }
    const rawNpu = hw.defaults?.defaults?.npu_mem;
    if (rawNpu && typeof rawNpu === "object") {
      for (const k of ["mem_size", "mem_bw", "mem_latency"]) {
        if (out[k] == null && rawNpu[k] != null) {
          const v = typeof rawNpu[k] === "object" ? rawNpu[k].value : rawNpu[k];
          if (typeof v === "number" && !Number.isNaN(v)) out[k] = v;
        }
      }
    }
    const spec = hw.defaults?.spec;
    if (spec && typeof spec === "object") {
      if (out.mem_size == null && typeof spec.memory_total_gib === "number") out.mem_size = spec.memory_total_gib;
      if (out.mem_bw == null && typeof spec.memory_bw_gbps === "number") out.mem_bw = spec.memory_bw_gbps;
    }
    return Object.keys(out).length ? out : null;
  }

  function applyHardwareDefaultsToInstance(inst, { overwrite = false } = {}) {
    if (!inst || typeof inst !== "object") return;
    if (!inst.hardware && Array.isArray(state.catalog.hardware) && state.catalog.hardware.length > 0) {
      inst.hardware = state.catalog.hardware[0].name;
    }
    const defMem = getHardwareDefaultNpuMem(inst.hardware);
    if (overwrite) {
      if (defMem) {
        inst.npu_mem = { ...defMem };
      } else if (inst.npu_mem && typeof inst.npu_mem === "object") {
        delete inst.npu_mem.mem_size;
        delete inst.npu_mem.mem_bw;
        delete inst.npu_mem.mem_latency;
        if (Object.keys(inst.npu_mem).length === 0) delete inst.npu_mem;
      }
      return;
    }
    if (!defMem) return;
    if (!inst.npu_mem || typeof inst.npu_mem !== "object") {
      inst.npu_mem = { ...defMem };
      return;
    }
    for (const k of ["mem_size", "mem_bw", "mem_latency"]) {
      if (inst.npu_mem[k] == null && defMem[k] != null) {
        inst.npu_mem[k] = defMem[k];
      }
    }
  }

  function syncClusterHardwareDefaults(cluster, { overwrite = false } = {}) {
    if (!cluster || !Array.isArray(cluster.nodes)) return;
    for (const node of cluster.nodes) {
      if (!node || !Array.isArray(node.instances)) continue;
      for (const inst of node.instances) {
        applyHardwareDefaultsToInstance(inst, { overwrite });
      }
    }
  }

  // --- Cluster & Instances Rendering ---
  function isClusterDpEnabled() {
    const nodes = state.spec.cluster?.nodes || [];
    return nodes.some((n) => (n.instances || []).some((inst) => Boolean(inst.dp_group)));
  }

  function setClusterDpMode(enabled) {
    const nodes = state.spec.cluster?.nodes || [];
    nodes.forEach((n) => {
      (n.instances || []).forEach((inst) => {
        if (enabled) {
          inst.dp_group = "A";
          inst.pd_type = null;
        } else {
          delete inst.dp_group;
        }
      });
    });
  }

  function renderCluster() {
    const c = state.spec.cluster;
    if (!Array.isArray(c.nodes)) c.nodes = [];
    c.num_nodes = c.nodes.length;
    $("#cluster-num-nodes").value = c.num_nodes;
    const dpModeSel = $("#cluster-dp-mode");
    if (dpModeSel) dpModeSel.value = isClusterDpEnabled() ? "on" : "off";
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
        const defaultHw = state.catalog.hardware[0]?.name || "RTXPRO6000";
        const newInst = {
          model_name: state.catalog.models[0]?.id || "meta-llama/Llama-3.1-8B",
          hardware: defaultHw,
          num_npus: 1, tp_size: 1, pp_size: 1, ep_size: 1,
          pd_type: null,
        };
        if (isClusterDpEnabled()) newInst.dp_group = "A";
        applyHardwareDefaultsToInstance(newInst, { overwrite: true });
        node.instances.push(newInst);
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
        if (!("pd_type" in inst)) inst.pd_type = null;
        const npu = inst.npu_mem || {};
        const hwInfo = hwMap.get(inst.hardware);
        const modelFull = (inst.model_name || "").toLowerCase();
        const modelShort = modelFull.split("/").pop();
        const hasProfile = hwInfo && hwInfo.profiled_models.some((m) => {
          const ml = m.toLowerCase();
          return ml === modelFull || ml.split("/").pop() === modelShort;
        });
        const profileHint = inst.hardware
          ? (hasProfile ? `已找到性能数据：profiler/perf/${inst.hardware}/${inst.model_name}` : `未在 profiler/perf/${inst.hardware} 中找到 ${inst.model_name} 的性能数据`)
          : "";

        const modelOptions = state.catalog.models.map((m) =>
          `<option value="${escapeHtml(m.id)}" ${m.id === inst.model_name ? "selected" : ""}>${escapeHtml(m.id)}${m.is_moe ? " [MoE]" : ""}</option>`
        ).join("");
        const customModel = inst.model_name && !state.catalog.models.some((m) => m.id === inst.model_name)
          ? `<option value="${escapeHtml(inst.model_name)}" selected>${escapeHtml(inst.model_name)} (自定义)</option>` : "";

        const hwOptions = state.catalog.hardware.map((h) => {
          const m = getHardwareDefaultNpuMem(h.name) || {};
          const specTag = (m.mem_size != null || m.mem_bw != null)
            ? ` (${[m.mem_size != null ? `${m.mem_size} GB` : null, m.mem_bw != null ? `${m.mem_bw} GB/s` : null].filter(Boolean).join(" · ")})`
            : "";
          return `<option value="${escapeHtml(h.name)}" ${h.name === inst.hardware ? "selected" : ""}>${escapeHtml(h.name + specTag)}</option>`;
        }).join("");
        const customHw = inst.hardware && !hwMap.has(inst.hardware)
          ? `<option value="${escapeHtml(inst.hardware)}" selected>${escapeHtml(inst.hardware)} (自定义)</option>` : "";
        const hwDefMem = getHardwareDefaultNpuMem(inst.hardware) || {};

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
              <span>PD 分离角色 pd_type</span>
              <select data-f="pd_type">
                <option value="" ${!inst.pd_type ? "selected" : ""}>null（混部）</option>
                <option value="prefill" ${inst.pd_type === "prefill" ? "selected" : ""}>prefill（预填充）</option>
                <option value="decode" ${inst.pd_type === "decode" ? "selected" : ""}>decode（解码）</option>
              </select>
            </label>
            <label class="field">
              <span>显存容量 npu_mem.mem_size (GB)</span>
              <input type="number" step="any" data-npu="mem_size" value="${npu.mem_size ?? ""}" placeholder="${hwDefMem.mem_size != null ? `默认 ${hwDefMem.mem_size}` : "硬件默认"}" />
            </label>
            <label class="field">
              <span>显存带宽 npu_mem.mem_bw (GB/s)</span>
              <input type="number" step="any" data-npu="mem_bw" value="${npu.mem_bw ?? ""}" placeholder="${hwDefMem.mem_bw != null ? `默认 ${hwDefMem.mem_bw}` : "硬件默认"}" />
            </label>
            <label class="field">
              <span>显存延迟 npu_mem.mem_latency (ns)</span>
              <input type="number" step="any" data-npu="mem_latency" value="${npu.mem_latency ?? ""}" placeholder="${hwDefMem.mem_latency != null ? `默认 ${hwDefMem.mem_latency}` : "0"}" />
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
            } else if (k === "pd_type") {
              const v = el.value.trim();
              if (v === "") {
                inst[k] = null;
              } else {
                inst[k] = v;
                // PD disaggregation cannot be combined with dp_group; clear cluster dp_group automatically
                setClusterDpMode(false);
              }
            } else if (k === "hardware") {
              inst.hardware = el.value;
              applyHardwareDefaultsToInstance(inst, { overwrite: true });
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

  function getAutogenOptions() {
    const mode = ($("#autogen-mode")?.value || "clos").trim();
    const numSpines = Math.max(1, Math.min(64, parseInt($("#autogen-spines")?.value, 10) || 2));
    const nvlinkBw = Math.max(1, Number($("#autogen-nvlink-bw")?.value) || 3600);
    const rdmaBw = Math.max(1, Number($("#autogen-rdma-bw")?.value) || 200);
    const uplinkBw = Math.max(1, Number($("#autogen-uplink-bw")?.value) || 200);
    return { mode, numSpines, nvlinkBw, rdmaBw, uplinkBw };
  }

  const MAX_GPUS_PER_NVSWITCH = 8;

  function getClusterNodeGpuLists(cluster) {
    const nodes = Array.isArray(cluster?.nodes) ? cluster.nodes : [];
    const nodeGpuLists = [];
    let cursor = 0;
    let splitFromLargeNode = false;
    for (const node of nodes) {
      const gpus = [];
      for (const inst of node.instances || []) {
        const cnt = Math.max(1, Number(inst.num_npus || (inst.tp_size || 1) * (inst.pp_size || 1)));
        for (let k = 0; k < cnt; k++) gpus.push(cursor++);
      }
      if (gpus.length > MAX_GPUS_PER_NVSWITCH) {
        splitFromLargeNode = true;
        for (let i = 0; i < gpus.length; i += MAX_GPUS_PER_NVSWITCH) {
          nodeGpuLists.push(gpus.slice(i, i + MAX_GPUS_PER_NVSWITCH));
        }
      } else {
        nodeGpuLists.push(gpus);
      }
    }
    return { nodeGpuLists, totalGpus: cursor, splitFromLargeNode };
  }

  function updateAutogenRatioHint() {
    const hint = $("#autogen-ratio-hint");
    if (!hint) return;
    const { nodeGpuLists, splitFromLargeNode } = getClusterNodeGpuLists(state.spec.cluster);
    if (nodeGpuLists.length <= 1) {
      hint.textContent = "当前仅 1 个物理主机（≤8 卡）：一键生成将只创建机内 NVSwitch，不需要 Leaf / Spine 交换机。";
      return;
    }
    const opts = getAutogenOptions();
    const numNodes = nodeGpuLists.length;
    const maxGpusPerNode = Math.max(1, ...nodeGpuLists.map((g) => g.length));
    const leafDownCount = opts.mode === "rail" ? numNodes : maxGpusPerNode;
    const leafCount = opts.mode === "rail" ? maxGpusPerNode : numNodes;
    const downBw = leafDownCount * opts.rdmaBw;
    const upBw = opts.numSpines * opts.uplinkBw;
    const ratio = downBw / Math.max(1, upBw);
    const nonBlockingSpines = Math.max(1, Math.ceil(downBw / Math.max(1, opts.uplinkBw)));
    const ratioLabel = ratio <= 1.001
      ? `<strong style="color:var(--ok)">${ratio.toFixed(2)}:1（无阻塞 Full-Bisection）</strong>`
      : `<strong style="color:var(--warn)">${ratio.toFixed(2)}:1 收敛</strong>（需 ${nonBlockingSpines} 台 Spine 可达 1:1 无阻塞）`;
    const splitNote = splitFromLargeNode ? `（单节点 >8 卡已按每 8 卡 1 台 NVSwitch 拆分为 ${numNodes} 个物理域）` : "";
    hint.innerHTML = `预计生成：${numNodes} 台 NVSwitch · ${leafCount} 台 Leaf · ${opts.numSpines} 台 Spine${splitNote} | 单台 Leaf 下行 ${downBw} Gbps (${leafDownCount}×${opts.rdmaBw}G) / 上行 ${upBw} Gbps (${opts.numSpines}×${opts.uplinkBw}G) = ${ratioLabel}`;
  }

  function buildDefaultNs3ForCluster(cluster, opts = {}) {
    const { nodeGpuLists, totalGpus } = getClusterNodeGpuLists(cluster);
    if (totalGpus <= 1) {
      return {
        dump_routes: true,
        config: { CC_MODE: 1, HEADROOM_FACTOR: 3, ENABLE_NETWORK_MONITOR: 1, ENABLE_COMM_TRACE: 2 },
      };
    }

    const mode = opts.mode || "clos";
    const numSpines = Math.max(1, Math.min(64, parseInt(opts.numSpines, 10) || 2));
    const nvlinkBw = Math.max(1, Number(opts.nvlinkBw) || 3600);
    const rdmaBw = Math.max(1, Number(opts.rdmaBw) || 200);
    const uplinkBw = Math.max(1, Number(opts.uplinkBw) || 200);

    const switches = [];
    const links = [];
    let nextSw = totalGpus;

    // Intra-node NVSwitch per node with >1 GPU
    for (const gpus of nodeGpuLists) {
      if (gpus.length > 1) {
        const sw = nextSw++;
        switches.push(sw);
        for (const g of gpus) {
          links.push({ src: g, dst: sw, bandwidth_gbps: nvlinkBw, latency_ns: 250, link_class: "nvlink" });
        }
      }
    }

    // Inter-node RDMA leaf-spine when there are multiple nodes
    if (nodeGpuLists.length > 1) {
      const leafIds = [];
      if (mode === "rail") {
        // Rail-Optimized: GPU local index k across all nodes connects to Leaf k
        const maxRails = Math.max(1, ...nodeGpuLists.map((g) => g.length));
        for (let r = 0; r < maxRails; r++) {
          const leaf = nextSw++;
          switches.push(leaf);
          leafIds.push(leaf);
          for (const gpus of nodeGpuLists) {
            if (r < gpus.length) {
              links.push({ src: gpus[r], dst: leaf, bandwidth_gbps: rdmaBw, latency_ns: 500, link_class: "rdma" });
            }
          }
        }
      } else {
        // Standard Clos: 1 Leaf (ToR) per node
        for (const gpus of nodeGpuLists) {
          const leaf = nextSw++;
          switches.push(leaf);
          leafIds.push(leaf);
          for (const g of gpus) {
            links.push({ src: g, dst: leaf, bandwidth_gbps: rdmaBw, latency_ns: 500, link_class: "rdma" });
          }
        }
      }
      const spineIds = [];
      for (let s = 0; s < numSpines; s++) {
        const sp = nextSw++;
        switches.push(sp);
        spineIds.push(sp);
      }
      for (const leaf of leafIds) {
        for (const sp of spineIds) {
          links.push({ src: leaf, dst: sp, bandwidth_gbps: uplinkBw, latency_ns: 500, link_class: "rdma" });
        }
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
      config: { CC_MODE: 1, HEADROOM_FACTOR: 3, ENABLE_NETWORK_MONITOR: 1, ENABLE_COMM_TRACE: 2 },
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

  function placeSwitchRowNonOverlapping(ids, y, links, pos, svgW, minGap) {
    if (!ids.length) return;
    const items = ids.map((id, i) => {
      const nbrXs = [];
      for (const l of links) {
        const s = Number(l.src), d = Number(l.dst);
        if (s === id && pos.has(d)) nbrXs.push(pos.get(d).x);
        else if (d === id && pos.has(s)) nbrXs.push(pos.get(s).x);
      }
      const target = nbrXs.length
        ? nbrXs.reduce((a, b) => a + b, 0) / nbrXs.length
        : ((i + 1) * svgW) / (ids.length + 1);
      return { id, target };
    });
    items.sort((a, b) => a.target - b.target || a.id - b.id);

    // Pool-adjacent-violators: merge colliding clusters and center each cluster on its mean target
    const blocks = [];
    for (const it of items) {
      blocks.push({ items: [it], sumTarget: it.target, center: it.target });
      while (blocks.length >= 2) {
        const b2 = blocks[blocks.length - 1];
        const b1 = blocks[blocks.length - 2];
        const b1Right = b1.center + ((b1.items.length - 1) * minGap) / 2;
        const b2Left = b2.center - ((b2.items.length - 1) * minGap) / 2;
        if (b2Left - b1Right < minGap - 1e-6) {
          blocks.pop();
          b1.items.push(...b2.items);
          b1.sumTarget += b2.sumTarget;
          b1.center = b1.sumTarget / b1.items.length;
        } else {
          break;
        }
      }
    }

    const xs = [];
    for (const b of blocks) {
      const start = b.center - ((b.items.length - 1) * minGap) / 2;
      for (let k = 0; k < b.items.length; k++) {
        xs.push(start + k * minGap);
      }
    }
    const pad = 48;
    const maxX = Math.max(pad, svgW - pad);
    if (xs[0] < pad) {
      const shift = pad - xs[0];
      for (let i = 0; i < xs.length; i++) xs[i] += shift;
    }
    if (xs[xs.length - 1] > maxX) {
      const shift = xs[xs.length - 1] - maxX;
      for (let i = 0; i < xs.length; i++) xs[i] -= shift;
    }
    for (let i = 0; i < items.length; i++) {
      pos.set(items[i].id, { x: Math.max(pad, Math.min(maxX, xs[i])), y });
    }
  }

  function renderTopologyGraphInto(wrap, statsEl, onEdgeClick) {
    if (!wrap) return;

    const c = state.spec.cluster || {};
    const ns3 = c.ns3 || {};
    const links = Array.isArray(ns3.links) ? ns3.links : [];
    const switches = Array.isArray(ns3.switches) ? ns3.switches.map(Number) : [];
    const switchSet = new Set(switches);

    // Build GPU -> Physical Host boxes (split logical nodes > 8 GPUs into 8-GPU NVSwitch domains)
    const nodeGroups = [];
    let gpuCursor = 0;
    let hostCursor = 0;
    for (let ni = 0; ni < (c.nodes || []).length; ni++) {
      const node = c.nodes[ni];
      const gpus = [];
      for (const inst of node.instances || []) {
        const cnt = Math.max(1, Number(inst.num_npus || (inst.tp_size || 1) * (inst.pp_size || 1)));
        for (let k = 0; k < cnt; k++) gpus.push(gpuCursor++);
      }
      if (gpus.length > MAX_GPUS_PER_NVSWITCH) {
        for (let i = 0; i < gpus.length; i += MAX_GPUS_PER_NVSWITCH) {
          nodeGroups.push({
            label: `主机 ${hostCursor++}（逻辑节点 ${ni}）`,
            gpus: gpus.slice(i, i + MAX_GPUS_PER_NVSWITCH),
          });
        }
      } else {
        nodeGroups.push({ label: `节点 ${ni}`, gpus });
        hostCursor++;
      }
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

    // Classify switches into tiers: nvlink switches, supernode switches, leaf switches (connected to GPUs), spine switches (only connected to switches)
    const nvSwitches = [];
    const supernodeSwitches = [];
    const leafSwitches = [];
    const spineSwitches = [];
    for (const sw of switches) {
      const adj = links.filter((l) => Number(l.src) === sw || Number(l.dst) === sw);
      const hasNv = adj.some((l) => l.link_class === "nvlink");
      const hasSuper = adj.some((l) => l.link_class === "supernode");
      const touchesGpu = adj.some((l) => {
        const other = Number(l.src) === sw ? Number(l.dst) : Number(l.src);
        return !switchSet.has(other);
      });
      if (hasNv) nvSwitches.push(sw);
      else if (hasSuper) supernodeSwitches.push(sw);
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

    const hasRdmaTier = leafSwitches.length > 0 || spineSwitches.length > 0;
    const ySpine = 42;
    const yLeaf = spineSwitches.length ? 126 : 56;
    const yGpu = hasRdmaTier ? ((leafSwitches.length ? yLeaf : ySpine) + 104) : 68;
    const yNv = yGpu + 96;
    const ySuper = nvSwitches.length ? (yNv + 68) : (yGpu + 96);
    const svgH = supernodeSwitches.length ? (ySuper + 44) : nvSwitches.length ? (yNv + 44) : (yGpu + 58);

    for (const grp of nodeGroups) {
      const startX = curX;
      grp.gpus.forEach((gid, idx) => {
        pos.set(gid, { x: curX + nodePad + idx * gpuGap, y: yGpu });
      });
      const width = Math.max(1, grp.gpus.length - 1) * gpuGap + nodePad * 2;
      nodeBoxes.push({ label: grp.label, x: startX - 10, y: yGpu - 26, w: width + 20, h: 68 });
      curX += width + nodeGap;
    }
    const naturalW = curX - nodeGap + marginX;
    const swMinGap = supernodeSwitches.length ? 104 : 92;
    const maxSwRow = Math.max(nvSwitches.length, supernodeSwitches.length, leafSwitches.length, spineSwitches.length);
    const swRowW = maxSwRow > 0 ? ((maxSwRow - 1) * swMinGap + 120) : 0;
    const svgW = Math.max(420, naturalW, swRowW);
    if (svgW > naturalW) {
      const shiftX = (svgW - naturalW) / 2;
      for (const p of pos.values()) p.x += shiftX;
      for (const nb of nodeBoxes) nb.x += shiftX;
    }

    placeSwitchRowNonOverlapping(nvSwitches, yNv, links, pos, svgW, swMinGap);
    placeSwitchRowNonOverlapping(supernodeSwitches, ySuper, links, pos, svgW, swMinGap);
    placeSwitchRowNonOverlapping(leafSwitches, yLeaf, links, pos, svgW, swMinGap);
    placeSwitchRowNonOverlapping(spineSwitches, ySpine, links, pos, svgW, swMinGap);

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
        `<text x="${nb.x + 8}" y="${nb.y + nb.h - 6}" fill="var(--muted)" font-size="11">${escapeHtml(nb.label)}</text>`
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
      const isSuper = supernodeSwitches.includes(sw);
      const isSpine = spineSwitches.includes(sw);
      const label = isNv ? `NVSw ${sw}` : isSuper ? `Supernode ${sw}` : isSpine ? `Spine ${sw}` : `Leaf ${sw}`;
      const border = isNv ? "#2ecc71" : isSuper ? "#a78bfa" : "#4f8cff";
      const boxW = isSuper ? 92 : 68;
      svgParts.push(
        `<rect x="${p.x - boxW / 2}" y="${p.y - 13}" width="${boxW}" height="26" rx="5" fill="var(--surface)" stroke="${border}" stroke-width="1.4" />`,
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
    $("#ns3-comm-trace").value = cfg.ENABLE_COMM_TRACE != null ? String(cfg.ENABLE_COMM_TRACE) : "";
    $("#ns3-host-delay").value = ns3.host_dispatch_latency_ns ?? "";
    $("#ns3-switches").value = Array.isArray(ns3.switches) ? ns3.switches.join(", ") : "";
    $("#ns3-max-subflows").value = ns3.max_subflows ?? "";
    $("#ns3-pxn").value = ns3.pxn ?? "";
    $("#ns3-pxn-chunk").value = ns3.pxn_chunk ?? "";
    const ncclSel = $("#ns3-nccl");
    if (ncclSel) {
      const nc = ns3.nccl;
      if (!nc) {
        ncclSel.value = "";
      } else if (nc === true || typeof nc !== "object" || nc.algo == null || nc.algo === "auto") {
        ncclSel.value = "auto";
      } else if (Array.isArray(nc.algo)) {
        const hasTree = nc.algo.includes("tree");
        const hasNvls = nc.algo.includes("nvls_tree");
        if (hasNvls && !hasTree) ncclSel.value = "nvls_tree";
        else if (hasTree && !hasNvls) ncclSel.value = "tree";
        else if (nc.algo.length === 1 && nc.algo[0] === "ring") ncclSel.value = "ring";
        else ncclSel.value = "auto";
      } else {
        ncclSel.value = "auto";
      }
    }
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
    updateAutogenRatioHint();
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
      $("#cmd-preview").textContent = `# 生成命令失败：${err.message}`;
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
    const totalSec = Math.max(0, Math.floor((t1 - t0) / 1000));
    if (totalSec < 60) return `${totalSec}s`;
    const m = Math.floor(totalSec / 60);
    const s = totalSec % 60;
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
          refreshRuns({ afterMutation: true });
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
  let taskPollTimer = null;
  let taskPollGeneration = 0;

  function updateTaskPolling({ refreshNow = false } = {}) {
    clearTimeout(taskPollTimer);
    const generation = ++taskPollGeneration;
    const tab = state.activeTab;
    if (document.hidden || (tab !== "runs" && tab !== "profiler")) return;

    const schedule = () => {
      if (generation !== taskPollGeneration || document.hidden) return;
      const count = tab === "runs" ? state.activeRunCount : profState.lastActiveCount;
      taskPollTimer = setTimeout(refresh, count > 0 ? ACTIVE_POLL_MS : IDLE_POLL_MS);
    };
    const refresh = async () => {
      if (generation !== taskPollGeneration || document.hidden) return;
      await (tab === "runs" ? refreshRuns() : refreshProfilerJobs());
      schedule();
    };
    if (refreshNow) refresh();
    else schedule();
  }

  // Join pending list reads on tab switches and polling. Mutations need a fresh
  // read even if the previous request was sent before the mutation completed.
  function coalesceListRefresh(load) {
    let pending = null;
    let followUp = null;
    const start = () => {
      pending = load().finally(() => { pending = null; });
      return pending;
    };
    return ({ afterMutation = false } = {}) => {
      if (!pending) return start();
      if (!afterMutation) return followUp || pending;
      if (!followUp) {
        followUp = pending.then(() => {
          followUp = null;
          return start();
        });
      }
      return followUp;
    };
  }

  const refreshRuns = coalesceListRefresh(loadRuns);

  function renderRunSettings(settings) {
    $("#max-concurrent").value = settings.max_concurrent;
    $("#disk-usage").textContent = `webui_runs 占用：${formatBytes(settings.runs_disk_bytes)}`;
  }

  async function loadRuns() {
    try {
      const runs = await api("/api/runs");
      const activeCount = runs.filter((r) => r.status === "running" || r.status === "queued").length;
      const countChanged = activeCount !== state.activeRunCount;
      state.activeRunCount = activeCount;
      if (countChanged && state.activeTab === "runs") updateTaskPolling();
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
        const runningAttr = (r.status === "running" && r.started_at)
          ? ` data-running-start="${escapeHtml(r.started_at)}"`
          : "";
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong>${escapeHtml(r.name)}</strong><br/><small class="muted">${escapeHtml(r.run_id)}</small></td>
          <td><span class="pill ${pillCls}">${escapeHtml(statusLabel)}</span>${errHint}</td>
          <td><strong${runningAttr}>${escapeHtml(durStr)}</strong>${startStr ? `<br/><small class="muted">${escapeHtml(startStr)}</small>` : ""}</td>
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
              await refreshRuns({ afterMutation: true });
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
            refreshRuns({ afterMutation: true });
          });
        }
        tr.querySelector('[data-a="del"]').addEventListener("click", async () => {
          if (!confirm(`确定删除任务 ${r.run_id} 及其所有产物吗？`)) return;
          await api(`/api/runs/${r.run_id}`, { method: "DELETE" });
          if (state.selectedRunId === r.run_id) state.selectedRunId = null;
          refreshRuns({ afterMutation: true });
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
          await refreshRuns({ afterMutation: true });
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

    // Communication topology visualization (per-collective & flow trace)
    const hasCommTrace = detail.backend === "ns3" && (
      files.some((f) => f.path === "comm_trace.sqlite") ||
      (files.some((f) => f.path === "ns3/output/comm_collectives.csv") &&
       files.some((f) => f.path === "ns3/output/comm_messages.csv"))
    );
    if (hasCommTrace) {
      const dump = detail.spec?.cluster?.ns3?.dump_routes;
      const routeFile = files.find((f) => f.path === "ns3/output/routes.txt" ||
        (typeof dump === "string" && (f.path === `ns3/output/${dump}` || dump.endsWith(`/${f.path}`))));
      initRunCommViz(runId, { routeFile: routeFile?.path, routePolicy: detail.spec?.cluster?.ns3?.route_policy });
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

  // --- Communication Topology Visualization Root (Per-Collective & Flow Trace) ---
  function initRunCommViz(runId, options) {
    stopCommPlayback();
    cancelCollectiveDetail();
    const ct = state.commTrace;
    ct.runId = runId;
    ct.hasCommTrace = true;
    ct.mode = "collectives";
    ct.overview = null;
    ct.layout = null;
    ct.framesData = null;
    ct.framesRequest = null;
    ct.frameIdx = 0;
    ct.currentCollId = null;
    ct.detail = null;
    ct.activeStepKey = "ALL";
    ct.microCursorNs = null;
    ct.selectedSfId = null;
    ct.filters = { iteration: "", domain: "ALL", commType: "ALL", faultOnly: false, query: "", offset: 0, limit: 400 };

    const box = $("#detail-comm-viz");
    if (!box) return;
    box.classList.remove("hidden");
    box.innerHTML = `
      <div class="comm-mode-tabs" id="comm-mode-tabs">
        <button class="comm-mode-tab active" data-cmode="collectives">逐次集合通信 &amp; 暂停逐流检视</button>
      </div>
      <div id="comm-viz-body"></div>
    `;
    loadCommTraceOverview(ct.runId, options).catch((err) => {
      const body = $("#comm-viz-body");
      if (body) body.innerHTML = `<div class="muted">逐次集合通信数据加载失败：${escapeHtml(err.message)}</div>`;
    });
  }

  function stopCommPlayback() {
    const ct = state.commTrace;
    ct.collPlaying = false;
    if (ct.collTimer) {
      clearInterval(ct.collTimer);
      ct.collTimer = null;
    }
    const cbtn = $("#ct-btn-play-colls");
    if (cbtn) cbtn.textContent = "▶ 播放逐集合通信";

    ct.stepPlaying = false;
    if (ct.stepTimer) {
      clearInterval(ct.stepTimer);
      ct.stepTimer = null;
    }
    const sbtn = $("#ct-btn-play-steps");
    if (sbtn) sbtn.textContent = "▶ 逐步回放顺序";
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
    const allGpus = topology.gpus || [];
    const shadowRanks = new Set(allGpus.filter((gpu) => gpu.is_shadow).map((gpu) => Number(gpu.id)));
    const visible = (id) => !shadowRanks.has(Number(id));
    const allLinks = topology.links || [];
    const links = allLinks.filter((link) => visible(link.src) && visible(link.dst));
    const linkClasses = new Map();
    for (const link of allLinks) {
      linkClasses.set(`${link.src}>${link.dst}`, link.link_class);
      linkClasses.set(`${link.dst}>${link.src}`, link.link_class);
    }
    const switches = Array.isArray(topology.switches) ? topology.switches.map(Number) : [];
    const switchSet = new Set(switches);
    const nodeGroups = Array.isArray(topology.nodes) ? topology.nodes : [];

    const nvSwitches = [];
    const supernodeSwitches = [];
    const leafSwitches = [];
    const spineSwitches = [];
    for (const sw of switches) {
      const adj = links.filter((l) => Number(l.src) === sw || Number(l.dst) === sw);
      const hasNv = adj.some((l) => l.link_class === "nvlink");
      const hasSuper = adj.some((l) => l.link_class === "supernode");
      const touchesGpu = adj.some((l) => {
        const other = Number(l.src) === sw ? Number(l.dst) : Number(l.src);
        return !switchSet.has(other);
      });
      if (hasNv) nvSwitches.push(sw);
      else if (hasSuper) supernodeSwitches.push(sw);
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

    const hasRdmaTier = leafSwitches.length > 0 || spineSwitches.length > 0;
    const ySpine = 44;
    const yLeaf = spineSwitches.length ? 132 : 58;
    const yGpu = hasRdmaTier ? ((leafSwitches.length ? yLeaf : ySpine) + 108) : 72;
    const yNv = yGpu + 100;
    const ySuper = nvSwitches.length ? (yNv + 72) : (yGpu + 100);
    const svgH = supernodeSwitches.length ? (ySuper + 48) : nvSwitches.length ? (yNv + 48) : (yGpu + 62);

    for (const grp of nodeGroups) {
      const gpus = (grp.gpus || []).filter(visible);
      if (!gpus.length) continue;
      const startX = curX;
      gpus.forEach((gid, idx) => {
        pos.set(Number(gid), { x: curX + nodePad + idx * gpuGap, y: yGpu });
      });
      const width = Math.max(1, gpus.length - 1) * gpuGap + nodePad * 2;
      nodeBoxes.push({
        nodeIdx: grp.node_idx,
        label: grp.label || `节点 ${grp.node_idx}`,
        x: startX - 10,
        y: yGpu - 28,
        w: width + 20,
        h: 72,
      });
      curX += width + nodeGap;
    }
    const naturalW = curX - nodeGap + marginX;
    const swMinGap = supernodeSwitches.length ? 106 : 96;
    const maxSwRow = Math.max(nvSwitches.length, supernodeSwitches.length, leafSwitches.length, spineSwitches.length);
    const swRowW = maxSwRow > 0 ? ((maxSwRow - 1) * swMinGap + 124) : 0;
    const svgW = Math.max(460, naturalW, swRowW);
    if (svgW > naturalW) {
      const shiftX = (svgW - naturalW) / 2;
      for (const p of pos.values()) p.x += shiftX;
      for (const nb of nodeBoxes) nb.x += shiftX;
    }

    placeSwitchRowNonOverlapping(nvSwitches, yNv, links, pos, svgW, swMinGap);
    placeSwitchRowNonOverlapping(supernodeSwitches, ySuper, links, pos, svgW, swMinGap);
    placeSwitchRowNonOverlapping(leafSwitches, yLeaf, links, pos, svgW, swMinGap);
    placeSwitchRowNonOverlapping(spineSwitches, ySpine, links, pos, svgW, swMinGap);

    return {
      svgW,
      svgH,
      pos,
      nodeBoxes,
      switches,
      switchSet,
      nvSwitches,
      supernodeSwitches,
      leafSwitches,
      spineSwitches,
      links,
      gpus: allGpus.filter((gpu) => visible(gpu.id)),
      shadowRanks,
      linkClasses,
    };
  }

  function commEndpoint(id) {
    const layout = state.commTrace.layout;
    return layout.shadowRanks.has(Number(id)) ? "虚拟接收端" : `GPU ${id}`;
  }

  function commPath(path) {
    const layout = state.commTrace.layout;
    if (!path) return "";
    const hops = path.split(">");
    const route = hops.map((hop) =>
      layout.shadowRanks.has(Number(hop)) ? commEndpoint(hop) : hop
    ).join(" → ");
    const classes = new Set();
    for (let i = 1; i < hops.length; i++) {
      const tier = layout.linkClasses.get(`${hops[i - 1]}>${hops[i]}`);
      if (tier) classes.add(tier === "nvlink" ? "NVLink" : tier.toUpperCase());
    }
    return classes.size ? `${route} [${[...classes].join(" / ")}]` : route;
  }

  function kvDisplayRoute(collective) {
    return kvPlayback.forCollective(state.commTrace.kvRoutes, collective);
  }

  function commLabel(collective) {
    if (collective.et_node_name?.startsWith("COMM_SEND_NODE_kv_proj_")) {
      const route = kvDisplayRoute(collective);
      if (route) return route.hops.length ? "KV cache 传输（对端映射示意）" : "KV cache 传输（已映射对端 GPU，交换路径未知）";
      if (collective.ranks.some((id) => state.commTrace.layout.shadowRanks.has(id))) {
        return "KV cache 传输（对端 GPU 未确定）";
      }
      return "KV cache 传输";
    }
    return collective.layer_label.replace(/GPU (\d+)/g, (_, id) => commEndpoint(id));
  }

  function visibleCommRanks(collective) {
    const layout = state.commTrace.layout;
    const route = kvDisplayRoute(collective);
    if (route) return [route.src, route.dst];
    return collective.ranks.map(Number).filter((id) => !layout.shadowRanks.has(id));
  }

  // --- Per-Collective Evolution Theater & Paused Per-Flow Inspector ---
  async function loadCommTraceOverview(runId, opts = {}) {
    stopCommPlayback();
    const ct = state.commTrace;
    const body = $("#comm-viz-body");
    if (!body) return;
    body.innerHTML = `<div class="muted" role="status" style="padding:14px 4px">正在加载通信追踪。首次打开时需要建立索引，大型仿真可能需要较长时间。</div>`;

    const overview = await api(`/api/runs/${encodeURIComponent(runId)}/comm-trace/overview`);
    if (state.selectedRunId !== runId || ct.mode !== "collectives") return;
    if (!overview || !overview.available) {
      body.innerHTML = `<div class="muted" style="padding:10px 4px">${escapeHtml(overview?.reason || "暂无逐次集合通信数据。")}</div>`;
      return;
    }
    const pairs = kvPlayback.pairReceivers(overview.topology.gpus || []);
    let routesText = null;
    if (pairs.size && opts.routeFile) {
      const url = `/api/runs/${encodeURIComponent(runId)}/files/${encodeURIComponent(opts.routeFile)}`;
      try {
        const response = await fetch(url);
        if (response.ok) routesText = await response.text();
      } catch {
        // The optional route dump may be removed while a run is open.
      }
      if (state.selectedRunId !== runId || ct.mode !== "collectives") return;
    }
    ct.kvRoutes = kvPlayback.makeRoutes(overview.topology, pairs, routesText, opts.routePolicy);
    ct.overview = overview;
    ct.layout = computeCommLayout(overview.topology);

    // Default to first iteration when there are many iterations so the scrubber spans one full iteration cleanly
    if (!opts.pausedAtNs && ct.filters.iteration === "" && (overview.iterations || []).length > 1 && overview.total_collectives > 400) {
      const faultIter = (overview.iterations || []).find((it) => it.fault_count > 0);
      ct.filters.iteration = String((faultIter || overview.iterations[0]).iteration);
    }

    renderCommTraceShell();

    if (opts.pausedAtNs != null) {
      const snap = await api(`/api/runs/${encodeURIComponent(runId)}/comm-trace/at?t_ns=${Math.round(opts.pausedAtNs)}`);
      if (state.selectedRunId !== runId || ct.mode !== "collectives") return;
      const first = (snap.collectives || [])[0];
      if (first) {
        ct.filters.iteration = String(first.iteration);
        const iterSel = $("#ct-filter-iter");
        if (iterSel) iterSel.value = ct.filters.iteration;
        await loadCommTraceFrames(runId, { selectCollId: first.coll_id, snapshotId: snap.snapshot_id, pausedAtNs: opts.pausedAtNs });
        return;
      }
    }
    await loadCommTraceFrames(runId, {});
  }

  function renderCommTraceShell() {
    const ct = state.commTrace;
    const ov = ct.overview;
    const body = $("#comm-viz-body");
    if (!body || !ov) return;

    const iterOpts = [
      `<option value="">全部迭代 (${(ov.iterations || []).length})</option>`,
      ...(ov.iterations || []).map((it) => {
        const fTag = it.fault_count > 0 ? ` ⚡${it.fault_count}` : "";
        return `<option value="${it.iteration}" ${ct.filters.iteration === String(it.iteration) ? "selected" : ""}>Iter ${it.iteration}${it.workload_id ? ` (${escapeHtml(it.workload_id)})` : ""} · ${it.count}次${fTag}</option>`;
      }),
    ].join("");

    const domainOpts = ["ALL", ...(ov.by_domain || []).map((d) => d.domain)];
    const typeOpts = ["ALL", ...(ov.by_type || []).map((t) => t.comm_type)];

    const chips = [
      `<span class="comm-viz-chip">集合通信总数 <strong>${(ov.total_collectives || 0).toLocaleString()}</strong></span>`,
      `<span class="comm-viz-chip">具体流 (QP) 总数 <strong>${(ov.total_subflows || ov.total_messages || 0).toLocaleString()}</strong></span>`,
      ov.fault_affected_collectives > 0
        ? `<span class="comm-viz-chip" style="border-color:var(--err)">⚡ 受故障影响 <strong style="color:var(--err)">${ov.fault_affected_collectives.toLocaleString()}</strong> 次</span>`
        : `<span class="comm-viz-chip">故障命中 <strong>0</strong></span>`,
      ov.rerouted_collectives > 0
        ? `<span class="comm-viz-chip" style="border-color:var(--warn)">↪ 中途重路由 <strong style="color:var(--warn)">${ov.rerouted_collectives}</strong> 次</span>`
        : "",
      ...(ov.by_domain || []).map((d) =>
        `<span class="comm-viz-chip">${escapeHtml(d.domain)}: <strong>${d.count.toLocaleString()}</strong> 次 (${formatBytes(d.bytes)})</span>`
      ),
    ].filter(Boolean).join("");

    body.innerHTML = `
      <div class="comm-viz-summary">${chips}</div>

      <div class="ct-filter-bar">
        <select id="ct-filter-iter">${iterOpts}</select>
        <select id="ct-filter-domain">
          ${domainOpts.map((d) => `<option value="${escapeHtml(d)}" ${ct.filters.domain === d ? "selected" : ""}>${d === "ALL" ? "通信域：全部" : escapeHtml(d)}</option>`).join("")}
        </select>
        <select id="ct-filter-type">
          ${typeOpts.map((t) => `<option value="${escapeHtml(t)}" ${ct.filters.commType === t ? "selected" : ""}>${t === "ALL" ? "原语：全部" : escapeHtml(t)}</option>`).join("")}
        </select>
        <input id="ct-search" type="search" placeholder="搜索层名/算子..." value="${escapeHtml(ct.filters.query)}" />
        <label class="checkbox-inline"><input id="ct-fault-only" type="checkbox" ${ct.filters.faultOnly ? "checked" : ""} /> 仅显示受故障影响</label>
        <span id="ct-list-count" class="muted" role="status" style="font-size:12px;margin-left:auto"></span>
        <button id="ct-page-prev" class="btn btn-secondary btn-sm" disabled>上一页</button>
        <button id="ct-page-next" class="btn btn-secondary btn-sm" disabled>下一页</button>
      </div>

      <div class="ct-theater">
        <div class="comm-viz-controls" style="margin-top:0">
          <button id="ct-btn-play-colls" class="btn btn-primary btn-sm">▶ 播放逐集合通信</button>
          <button id="ct-btn-prev-frame" class="btn btn-secondary btn-sm" title="上一次集合通信">◀ 上一笔</button>
          <button id="ct-btn-next-frame" class="btn btn-secondary btn-sm" title="下一次集合通信">下一笔 ▶</button>
          <select id="ct-play-speed" title="逐集合通信播放速度">
            <option value="1500" ${ct.playSpeedMs === 1500 ? "selected" : ""}>0.7 笔/s</option>
            <option value="600" ${ct.playSpeedMs === 600 ? "selected" : ""}>1.6 笔/s</option>
            <option value="320" ${ct.playSpeedMs === 320 ? "selected" : ""}>3 笔/s</option>
            <option value="140" ${ct.playSpeedMs === 140 ? "selected" : ""}>7 笔/s</option>
            <option value="65" ${ct.playSpeedMs === 65 ? "selected" : ""}>15 笔/s</option>
          </select>
          <button id="ct-btn-jump-fault" class="btn btn-secondary btn-sm hidden">⚡ 跳到故障集合通信</button>
          <span id="ct-now-ticker" class="comm-viz-time"></span>
        </div>

        <div class="ct-scrubber-wrap" id="ct-scrubber-wrap" title="每一格代表一次集合通信：绿=TP · 蓝=DP/EP · 紫=PP · 红=受故障影响；点击或拖动切换并暂停查看该次集合通信的各流状态">
          <div id="ct-scrubber-scroll" class="ct-scrubber-scroll" tabindex="0" aria-label="横向滚动集合通信时间轴">
            <div id="ct-scrubber-track">
              <div id="ct-scrubber-svg"></div>
              <input id="ct-frame-scrubber" class="comm-scrubber" type="range" min="0" max="0" value="0" aria-label="当前集合通信" />
            </div>
          </div>
        </div>

        <div id="ct-theater-stage"></div>
      </div>

      <div id="ct-paused-panel"></div>
    `;

    const triggerReload = () => {
      stopCommPlayback();
      ct.filters.offset = 0;
      loadCommTraceFrames(ct.runId, {});
    };
    $("#ct-filter-iter").addEventListener("change", (e) => { ct.filters.iteration = e.target.value; triggerReload(); });
    $("#ct-filter-domain").addEventListener("change", (e) => { ct.filters.domain = e.target.value; triggerReload(); });
    $("#ct-filter-type").addEventListener("change", (e) => { ct.filters.commType = e.target.value; triggerReload(); });
    $("#ct-fault-only").addEventListener("change", (e) => { ct.filters.faultOnly = e.target.checked; triggerReload(); });
    let searchT = null;
    $("#ct-search").addEventListener("input", (e) => {
      ct.filters.query = e.target.value;
      clearTimeout(searchT);
      searchT = setTimeout(triggerReload, 220);
    });
    const navigate = (direction) => {
      if (ct.filters.iteration !== "") {
        const iterations = ct.overview.iterations || [];
        const current = iterations.findIndex((it) => String(it.iteration) === ct.filters.iteration);
        const target = current >= 0 ? iterations[current + direction] : null;
        if (target) {
          ct.filters.iteration = String(target.iteration);
          $("#ct-filter-iter").value = ct.filters.iteration;
          triggerReload();
        }
        return;
      }
      const page = ct.framesData;
      if (!page) return;
      const offset = page.offset + direction * page.limit;
      if (offset !== page.offset && offset >= 0 && offset < page.total) {
        loadCommTraceFrames(ct.runId, { offset });
      }
    };
    $("#ct-page-prev").addEventListener("click", () => navigate(-1));
    $("#ct-page-next").addEventListener("click", () => navigate(1));

    // Playback theater controls
    $("#ct-btn-play-colls").addEventListener("click", () => {
      const frames = ct.framesData?.frames || [];
      if (!frames.length) return;
      if (ct.collPlaying) {
        pauseOnCurrentCollective();
      } else {
        startCollectivePlayback();
      }
    });
    $("#ct-btn-prev-frame").addEventListener("click", () => {
      const frames = ct.framesData?.frames || [];
      if (!frames.length) return;
      stopCommPlayback();
      ct.frameIdx = Math.max(0, ct.frameIdx - 1);
      pauseOnCurrentCollective();
    });
    $("#ct-btn-next-frame").addEventListener("click", () => {
      const frames = ct.framesData?.frames || [];
      if (!frames.length) return;
      stopCommPlayback();
      ct.frameIdx = Math.min(frames.length - 1, ct.frameIdx + 1);
      pauseOnCurrentCollective();
    });
    $("#ct-play-speed").addEventListener("change", (e) => {
      ct.playSpeedMs = Number(e.target.value) || 320;
      if (ct.collPlaying) {
        stopCommPlayback();
        startCollectivePlayback();
      }
    });
    $("#ct-frame-scrubber").addEventListener("input", (e) => {
      const frames = ct.framesData?.frames || [];
      if (!frames.length) return;
      stopCommPlayback();
      cancelCollectiveDetail();
      ct.frameIdx = Math.max(0, Math.min(frames.length - 1, Number(e.target.value) || 0));
      renderCollectivePlaybackFrame(ct.frameIdx);
      $("#ct-paused-panel").textContent = "松开进度条后加载逐流详情。";
    });
    $("#ct-frame-scrubber").addEventListener("change", () => {
      pauseOnCurrentCollective();
    });
    $("#ct-scrubber-svg").addEventListener("click", (ev) => {
      const frames = ct.framesData?.frames || [];
      if (!frames.length) return;
      const rect = ev.currentTarget.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      stopCommPlayback();
      ct.frameIdx = Math.min(frames.length - 1, Math.floor(frac * frames.length));
      pauseOnCurrentCollective();
    });
    $("#ct-btn-jump-fault").addEventListener("click", () => {
      const frames = ct.framesData?.frames || [];
      const fIdx = frames.findIndex((f, i) => i > ct.frameIdx && f.fault_affected);
      const target = fIdx >= 0 ? fIdx : frames.findIndex((f) => f.fault_affected);
      if (target >= 0) {
        stopCommPlayback();
        ct.frameIdx = target;
        pauseOnCurrentCollective();
      }
    });
  }

  function startCollectivePlayback() {
    const ct = state.commTrace;
    const frames = ct.framesData?.frames || [];
    if (!frames.length) return;
    stopCommPlayback();
    cancelCollectiveDetail();
    if (ct.frameIdx >= frames.length - 1) ct.frameIdx = 0;
    ct.collPlaying = true;
    const btn = $("#ct-btn-play-colls");
    if (btn) btn.textContent = "⏸ 暂停并检视流详情";
    // During playback, show compact live hint below topology instead of heavy flow table thrash
    const pausedPanel = $("#ct-paused-panel");
    if (pausedPanel) {
      pausedPanel.innerHTML = `<div class="ct-playing-hint">
        <span>正在按集合通信顺序回放拓扑状态。点击 <strong>「⏸ 暂停并检视流详情」</strong> 或拖动上方进度条，可定格并展开当前集合通信的逐流详情。</span>
        <button id="ct-hint-pause-btn" class="btn btn-primary btn-sm">⏸ 暂停并检视流状态</button>
      </div>`;
      const hbtn = $("#ct-hint-pause-btn");
      if (hbtn) hbtn.addEventListener("click", () => pauseOnCurrentCollective());
    }
    renderCollectivePlaybackFrame(ct.frameIdx);
    ct.collTimer = setInterval(() => {
      if (!ct.collPlaying || !ct.framesData) return;
      if (ct.frameIdx >= ct.framesData.frames.length - 1) {
        pauseOnCurrentCollective();
        return;
      }
      ct.frameIdx += 1;
      renderCollectivePlaybackFrame(ct.frameIdx);
    }, ct.playSpeedMs);
  }

  function pauseOnCurrentCollective(pausedAtNs = null) {
    stopCommPlayback();
    const ct = state.commTrace;
    const frames = ct.framesData?.frames || [];
    const fr = frames[ct.frameIdx];
    if (!fr) return;
    renderCollectivePlaybackFrame(ct.frameIdx);
    loadCollectiveDetail(ct.runId, fr.coll_id, { pausedAtNs });
  }

  async function loadCommTraceFrames(runId, opts = {}) {
    stopCommPlayback();
    cancelCollectiveDetail();
    const ct = state.commTrace;
    const request = {};
    ct.framesRequest = request;
    const f = ct.filters;
    const isIteration = f.iteration !== "";
    const params = new URLSearchParams();
    if (isIteration) {
      params.set("iteration", f.iteration);
      params.set("whole_iteration", "true");
    }
    if (f.domain && f.domain !== "ALL") params.set("domain", f.domain);
    if (f.commType && f.commType !== "ALL") params.set("comm_type", f.commType);
    if (f.faultOnly) params.set("fault_only", "true");
    if (f.query) params.set("q", f.query);
    params.set("limit", String(isIteration ? 600 : f.limit));
    const offset = opts.offset ?? f.offset;
    params.set("offset", String(offset));

    const cntEl = $("#ct-list-count");
    const prevBtn = $("#ct-page-prev");
    const nextBtn = $("#ct-page-next");
    if (cntEl) cntEl.textContent = "正在加载回放窗口…";
    if (prevBtn) {
      prevBtn.textContent = isIteration ? "上一轮" : "上一页";
      prevBtn.disabled = true;
    }
    if (nextBtn) {
      nextBtn.textContent = isIteration ? "下一轮" : "下一页";
      nextBtn.disabled = true;
      nextBtn.title = "正在加载回放窗口";
    }

    const updatePagination = (page) => {
      if (isIteration) {
        const iterations = ct.overview.iterations || [];
        const current = iterations.findIndex((it) => String(it.iteration) === f.iteration);
        if (prevBtn) prevBtn.disabled = current <= 0;
        if (nextBtn) {
          nextBtn.disabled = current < 0 || current >= iterations.length - 1;
          nextBtn.title = nextBtn.disabled ? "已到最后一轮" : "切换到下一个迭代";
        }
        return;
      }
      if (prevBtn) prevBtn.disabled = !page || page.offset <= 0;
      if (!nextBtn) return;
      nextBtn.disabled = !page || page.offset + page.limit >= page.total;
      nextBtn.title = nextBtn.disabled ? "当前筛选范围没有下一页" : "加载当前筛选范围的下一页";
    };

    const isCurrent = () => ct.framesRequest === request && state.selectedRunId === runId && ct.mode === "collectives";
    const showError = (message) => {
      if (cntEl) cntEl.textContent = message;
      updatePagination(opts.offset != null ? ct.framesData : null);
      const panel = $("#ct-paused-panel");
      if (panel) panel.innerHTML = `<div class="ct-playing-hint" role="status">${escapeHtml(message)}</div>`;
    };
    let data;
    try {
      data = await api(`/api/runs/${encodeURIComponent(runId)}/comm-trace/frames?${params.toString()}`);
    } catch (err) {
      if (isCurrent()) showError(`回放窗口加载失败：${err.message}`);
      return;
    }
    if (!isCurrent()) return;
    if (!data?.available) {
      showError(data?.reason || "暂无回放数据。");
      return;
    }
    if (isIteration && !data.whole_iteration && data.frames.length < data.total) {
      showError("当前后端尚不支持整轮回放，请在 WebUI 重启后重试。");
      return;
    }
    stopCommPlayback();
    ct.framesData = data;
    f.offset = data.offset;
    const frames = data.frames || [];

    if (cntEl) {
      const from = frames.length ? (data.offset + 1) : 0;
      const to = Math.min(data.total, data.offset + frames.length);
      cntEl.textContent = isIteration
        ? `Iter ${f.iteration} · 当前筛选共 ${data.total.toLocaleString()} 次集合通信`
        : `当前窗口 ${from}–${frames.length ? to : 0} / 共 ${data.total.toLocaleString()} 次集合通信`;
    }
    updatePagination(data);

    const faultBtn = $("#ct-btn-jump-fault");
    if (faultBtn) {
      const fCount = frames.filter((x) => x.fault_affected).length;
      faultBtn.classList.toggle("hidden", fCount === 0);
      if (fCount > 0) faultBtn.textContent = `⚡ 跳到故障集合通信 (${fCount})`;
    }

    const scrubber = $("#ct-frame-scrubber");
    if (scrubber) {
      scrubber.min = "0";
      scrubber.max = String(Math.max(0, frames.length - 1));
    }

    renderCollectiveScrubberSvg();

    if (frames.length === 0) {
      const stg = $("#ct-theater-stage");
      if (stg) stg.innerHTML = `<div class="muted" style="padding:14px;text-align:center">当前过滤条件下无匹配的集合通信记录。</div>`;
      const pp = $("#ct-paused-panel");
      if (pp) pp.innerHTML = "";
      return;
    }

    let initIdx = 0;
    if (opts.selectCollId != null && opts.snapshotId === data.snapshot_id) {
      const found = frames.findIndex((fr) => fr.coll_id === opts.selectCollId);
      if (found >= 0) initIdx = found;
    }
    ct.frameIdx = initIdx;
    pauseOnCurrentCollective(opts.pausedAtNs);
  }

  function renderCollectiveScrubberSvg() {
    const ct = state.commTrace;
    const frames = ct.framesData?.frames || [];
    const wrap = $("#ct-scrubber-svg");
    if (!wrap) return;
    const scroll = $("#ct-scrubber-scroll");
    const track = $("#ct-scrubber-track");
    track.style.minWidth = ct.filters.iteration !== "" ? `${frames.length * 4}px` : "";
    scroll.scrollLeft = 0;
    scroll.hidden = frames.length === 0;
    if (!frames.length) {
      wrap.innerHTML = "";
      return;
    }
    const W = 1000, H = 54;
    const n = frames.length;
    const barW = W / n;
    const maxLogDur = frames.reduce((max, f) => Math.max(max, Math.log10(Math.max(100, f.duration_ns || 100))), 1);
    const parts = [];

    for (let i = 0; i < n; i++) {
      const f = frames[i];
      const x = (i / Math.max(1, n)) * W;
      const h = Math.max(6, (Math.log10(Math.max(100, f.duration_ns || 100)) / maxLogDur) * (H - 12));
      const fill = f.fault_affected ? "#ef4444"
        : f.domain === "TP" ? "#2ecc71"
        : f.domain === "PP" ? "#a78bfa"
        : "#4f8cff";
      parts.push(`<rect x="${x}" y="${(H - h).toFixed(1)}" width="${barW * 0.85}" height="${h.toFixed(1)}" fill="${fill}" opacity="${f.fault_affected ? 1 : 0.82}" />`);
    }
    parts.push(`<line id="ct-scrubber-cursor" x1="0" y1="0" x2="0" y2="${H}" stroke="#fbbf24" stroke-width="2.6" />`);
    parts.push(
      `<text x="4" y="10" fill="var(--muted)" font-size="9.5">#${frames[0].coll_id} (${formatMsExact(frames[0].start_ns)})</text>`,
      `<text x="${W - 4}" y="10" text-anchor="end" fill="var(--muted)" font-size="9.5">#${frames[n - 1].coll_id} (${formatMsExact(frames[n - 1].end_ns)}) · 共 ${n} 笔</text>`
    );
    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">${parts.join("")}</svg>`;
  }

  function renderCollectivePlaybackFrame(idx) {
    const ct = state.commTrace;
    const frames = ct.framesData?.frames || [];
    const layout = ct.layout;
    if (!frames[idx] || !layout) return;
    const route = kvDisplayRoute(frames[idx]);
    const fr = kvPlayback.frameView(frames[idx], route);

    const scrubber = $("#ct-frame-scrubber");
    if (scrubber) scrubber.value = String(idx);
    const cursor = $("#ct-scrubber-cursor");
    if (cursor) {
      const cx = ((idx + 0.5) / Math.max(1, frames.length)) * 1000;
      cursor.setAttribute("x1", cx.toFixed(1));
      cursor.setAttribute("x2", cx.toFixed(1));
      const scroll = $("#ct-scrubber-scroll");
      if (scroll.scrollWidth > scroll.clientWidth) {
        const cursorPx = cx / 1000 * scroll.scrollWidth;
        if (cursorPx < scroll.scrollLeft || cursorPx >= scroll.scrollLeft + scroll.clientWidth) {
          scroll.scrollLeft = cursorPx - scroll.clientWidth / 2;
        }
      }
    }
    const ticker = $("#ct-now-ticker");
    if (ticker) {
      const fTxt = fr.fault_affected ? " · ⚡故障" : "";
      ticker.textContent = `[${idx + 1}/${frames.length}] #${fr.coll_id} · 开始于 ${formatMsExact(fr.start_ns)}（仿真时间） · Iter ${fr.iteration} · ${commLabel(fr)} · ${fr.domain} ${fr.comm_type} · {${visibleCommRanks(fr).map(commEndpoint).join(", ")}} · 耗时 ${formatNs(fr.duration_ns)}${fTxt}`;
    }

    // Fast in-memory topology rendering (no HTTP call!)
    const stage = $("#ct-theater-stage");
    if (!stage) return;
    const partRanks = new Set(visibleCommRanks(fr));
    const edgeMap = new Map();
    const touchedSwitches = new Set();
    let maxBytes = 1;
    for (const e of fr.edges || []) {
      const k = `${Math.min(e[0], e[1])}-${Math.max(e[0], e[1])}`;
      edgeMap.set(k, { bytes: e[2], flows: e[3], fault: Boolean(e[4]) });
      if (e[2] > maxBytes) maxBytes = e[2];
      if (layout.switchSet.has(e[0])) touchedSwitches.add(e[0]);
      if (layout.switchSet.has(e[1])) touchedSwitches.add(e[1]);
    }

    const { svgW, svgH, pos, nodeBoxes, switches, nvSwitches, supernodeSwitches, spineSwitches, links, gpus } = layout;
    const domColor = fr.fault_affected && !route ? "#ef4444" : fr.domain === "TP" ? "#2ecc71" : fr.domain === "PP" ? "#a78bfa" : "#4f8cff";

    const svgParts = [
      `<defs>
        <marker id="pb-arr-ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="${domColor}"/></marker>
        <marker id="pb-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#ef4444"/></marker>
      </defs>`,
    ];
    for (const nb of nodeBoxes) {
      svgParts.push(
        `<rect x="${nb.x}" y="${nb.y}" width="${nb.w}" height="${nb.h}" rx="8" fill="var(--row-hover)" stroke="var(--border)" stroke-width="1" stroke-dasharray="4 3" />`,
        `<text x="${nb.x + 8}" y="${nb.y + nb.h - 6}" fill="var(--muted)" font-size="10.5">${escapeHtml(nb.label)}</text>`
      );
    }
    links.forEach((lk) => {
      const s = Number(lk.src), d = Number(lk.dst);
      const ps = pos.get(s), pd = pos.get(d);
      if (!ps || !pd) return;
      const k = `${Math.min(s, d)}-${Math.max(s, d)}`;
      const es = edgeMap.get(k);
      const stroke = es ? (es.fault ? "#ef4444" : domColor) : "#94a3b8";
      const w = es ? (es.fault ? 2.6 : 2.2) : 1.2;
      const op = es ? 0.88 : 0.2;
      svgParts.push(
        `<line class="topo-edge-vis${es && es.fault ? " comm-link-fault" : ""}" x1="${ps.x}" y1="${ps.y}" x2="${pd.x}" y2="${pd.y}" stroke="${stroke}" stroke-width="${w}" stroke-linecap="round" opacity="${op}" ${es && es.fault ? 'stroke-dasharray="5 3"' : ""} />`
      );
      if (es) {
        const mx = (ps.x + pd.x) / 2, my = (ps.y + pd.y) / 2;
        svgParts.push(
          `<rect x="${mx - 24}" y="${my - 8}" width="48" height="16" rx="8" fill="var(--surface)" stroke="${stroke}" stroke-width="1" opacity="0.95" />`,
          `<text x="${mx}" y="${my + 3.2}" text-anchor="middle" fill="var(--text)" font-size="9" font-weight="600">${escapeHtml(formatBytes(es.bytes))}</text>`
        );
      }
    });
    (fr.arrows || []).forEach((ar, ai) => {
      const hops = ar[0] || [];
      const fhit = Boolean(ar[1]);
      const pts = hops.map((nid) => pos.get(nid));
      if (pts.length < 2 || pts.some((point) => !point)) return;
      const offset = (ai % 2 === 0 ? 1 : -1) * 2.5;
      const dStr = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${(p.x + offset * 0.4).toFixed(1)} ${(p.y + offset).toFixed(1)}`).join(" ");
      svgParts.push(
        `<path class="comm-link-flow" d="${dStr}" fill="none" stroke="${fhit ? "#ef4444" : domColor}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="6 16" marker-end="${fhit ? "url(#pb-arr-red)" : "url(#pb-arr-ok)"}" opacity="0.92" />`
      );
    });
    for (const sw of switches) {
      const p = pos.get(sw);
      if (!p) continue;
      const isNv = nvSwitches.includes(sw);
      const isSuper = (supernodeSwitches || []).includes(sw);
      const isSpine = spineSwitches.includes(sw);
      const label = isNv ? `NVSw ${sw}` : isSuper ? `Supernode ${sw}` : isSpine ? `Spine ${sw}` : `Leaf ${sw}`;
      const used = touchedSwitches.has(sw);
      const border = isNv ? "#2ecc71" : isSuper ? "#a78bfa" : "#4f8cff";
      const boxW = isSuper ? 92 : 70;
      svgParts.push(
        `<rect x="${p.x - boxW / 2}" y="${p.y - 13}" width="${boxW}" height="26" rx="6" fill="var(--surface)" stroke="${border}" stroke-width="${used ? 1.8 : 1.1}" opacity="${used ? 1 : 0.35}" />`,
        `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="var(--text)" font-size="10.5" font-weight="600" opacity="${used ? 1 : 0.45}">${label}</text>`
      );
    }
    for (const g of gpus) {
      const gid = Number(g.id);
      const p = pos.get(gid);
      if (!p) continue;
      const inG = partRanks.has(gid);
      const stroke = inG ? domColor : "var(--border)";
      if (inG) svgParts.push(`<circle cx="${p.x}" cy="${p.y}" r="17.5" fill="none" stroke="${stroke}" stroke-width="1.3" opacity="0.45" />`);
      svgParts.push(
        `<circle cx="${p.x}" cy="${p.y}" r="14" fill="var(--surface-2)" stroke="${stroke}" stroke-width="${inG ? 1.8 : 1.1}" opacity="${inG ? 1 : 0.35}" />`,
        `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="var(--text)" font-size="10.5" font-weight="600" opacity="${inG ? 1 : 0.4}">${gid}</text>`
      );
    }

    stage.innerHTML = `<div class="comm-viz-stage"><svg viewBox="0 0 ${svgW} ${svgH}" style="max-height:320px" xmlns="http://www.w3.org/2000/svg">${svgParts.join("")}</svg></div>`;
  }

  function cancelCollectiveDetail() {
    const ct = state.commTrace;
    ct.detailRequest?.abort();
    ct.detailRequest = null;
  }

  async function loadCollectiveDetail(runId, collId, opts = {}) {
    const ct = state.commTrace;
    const panel = $("#ct-paused-panel");
    if (!panel) return;
    cancelCollectiveDetail();
    ct.detail = null;
    const request = new AbortController();
    ct.detailRequest = request;
    panel.innerHTML = `<div class="ct-playing-hint" role="status">已暂停于集合通信 #${collId}，正在加载逐流详情…</div>`;

    const isCurrent = () => ct.detailRequest === request && state.selectedRunId === runId
      && ct.mode === "collectives" && !ct.collPlaying;
    const snapshotId = ct.framesData?.snapshot_id;
    const query = snapshotId ? `?snapshot_id=${encodeURIComponent(snapshotId)}` : "";
    let detail;
    try {
      detail = await api(`/api/runs/${encodeURIComponent(runId)}/comm-trace/collectives/${collId}${query}`, { signal: request.signal });
    } catch (err) {
      if (isCurrent()) {
        panel.innerHTML = `<div class="ct-playing-hint" role="status">逐流详情加载失败：${escapeHtml(err.message)}</div>`;
        ct.detailRequest = null;
      }
      return;
    }
    if (!isCurrent()) return;
    ct.detailRequest = null;
    if (!detail?.available) {
      const reason = detail?.snapshot_changed ? "通信追踪索引已更新，请刷新回放窗口。" : (detail?.reason || "暂无逐流详情。");
      panel.innerHTML = `<div class="ct-playing-hint" role="status"><span>${escapeHtml(reason)}</span>
        ${detail?.snapshot_changed ? '<button type="button" class="btn btn-secondary btn-sm">刷新回放窗口</button>' : ""}</div>`;
      panel.querySelector("button")?.addEventListener("click", () => {
        panel.innerHTML = `<div class="ct-playing-hint" role="status">正在刷新回放窗口…</div>`;
        loadCommTraceFrames(runId);
      });
      return;
    }

    ct.currentCollId = collId;
    ct.detail = detail;
    ct.activeStepKey = "ALL";
    ct.selectedSfId = null;

    const c = detail.collective;
    if (opts.pausedAtNs != null && opts.pausedAtNs >= c.start_ns && opts.pausedAtNs <= c.end_ns) {
      ct.microCursorNs = opts.pausedAtNs;
    } else {
      const flows = getCollectiveConcreteFlows(detail);
      if (flows.length > 0) {
        ct.microCursorNs = Math.round((flows[0].start_ns + flows[0].end_ns) / 2);
      } else {
        ct.microCursorNs = Math.round((c.start_ns + c.end_ns) / 2);
      }
    }

    renderCollectiveInspector();
  }

  function getCollectiveConcreteFlows(detail) {
    if (!detail) return [];
    if (Array.isArray(detail.subflows) && detail.subflows.length > 0) {
      return detail.subflows;
    }
    // Fallback when ENABLE_COMM_TRACE=1 (message-level only)
    return (detail.messages || []).map((m) => {
      const firstPath = (m.paths_summary || "").split(";")[0]?.split("*")[0] || `${m.src}>${m.dst}`;
      return {
        sf_id: m.msg_id,
        msg_id: m.msg_id,
        leg: 0,
        src: m.src,
        dst: m.dst,
        sport: 0,
        dport: 0,
        size_bytes: m.size_bytes,
        start_ns: m.start_ns,
        end_ns: m.end_ns,
        fct_ns: m.max_fct_ns || Math.max(0, m.end_ns - m.start_ns),
        standalone_fct_ns: 0,
        slowdown: 1.0,
        path_start: firstPath,
        path_end: firstPath,
        hops: firstPath.split(">").filter((x) => /^\d+$/.test(x)).map(Number),
        rerouted: false,
        fault_hit: "",
        phase_idx: m.phase_idx,
        phase_op: m.phase_op,
        step_idx: m.step_idx,
        chunk_idx: m.chunk_idx,
        nccl_fid: m.nccl_fid,
        pxn_proxy: m.pxn_proxy,
      };
    });
  }

  function getOrderedStepKeys(detail) {
    const keys = [];
    for (const ph of detail.phases || []) {
      for (const st of ph.steps || []) {
        keys.push({
          key: `${ph.phase_idx}:${st.step_idx}`,
          phase_idx: ph.phase_idx,
          phase_op: ph.phase_op,
          step_idx: st.step_idx,
          label: `P${ph.phase_idx} ${ph.phase_op.replace("REDUCE_SCATTER", "RS").replace("ALL_GATHER", "AG").replace("ALL_REDUCE", "AR").replace("ALL_TO_ALL", "A2A")} · Step ${st.step_idx} (${st.message_count}条)`,
          start_ns: st.start_ns,
          end_ns: st.end_ns,
        });
      }
    }
    return keys;
  }

  function renderCollectiveInspector() {
    const ct = state.commTrace;
    const detail = ct.detail;
    const insp = $("#ct-paused-panel");
    if (!insp || !detail) return;

    const c = detail.collective;
    const stepKeys = getOrderedStepKeys(detail);
    const spanNs = Math.max(1, c.end_ns - c.start_ns);
    const curFrac = Math.max(0, Math.min(1000, Math.round(((ct.microCursorNs - c.start_ns) / spanNs) * 1000)));

    const stepPillsHtml = [
      `<button class="ct-step-pill${ct.activeStepKey === "ALL" ? " active" : ""}" data-skey="ALL">全部步骤叠加 (${stepKeys.length} 步)</button>`,
      ...stepKeys.map((sk) =>
        `<button class="ct-step-pill${ct.activeStepKey === sk.key ? " active" : ""}" data-skey="${escapeHtml(sk.key)}">${escapeHtml(sk.label)}</button>`
      ),
    ].join("");

    // Ensure the main theater stage hosts #ct-topo-svg + #ct-topo-hover cleanly
    const stage = $("#ct-theater-stage");
    if (stage) {
      stage.innerHTML = `
        <div class="comm-viz-stage">
          <div id="ct-topo-svg"></div>
          <div id="ct-topo-hover" class="topo-hover-bar">已暂停：点击下方任意具体流或泳道箭头，可在上方拓扑中锁定高亮该流的完整逐跳路径与实时速率</div>
        </div>
      `;
    }

    insp.innerHTML = `
      <div class="ct-inspector">
        <div class="ct-paused-banner">
          <span>
            <strong>⏸ 已暂停于集合通信 #${c.coll_id}：${escapeHtml(commLabel(c))}</strong>
            <span class="pill pill-muted" style="margin-left:6px">${escapeHtml(c.domain)} · ${escapeHtml(c.comm_type)} · ${escapeHtml(c.algo)}</span>
            ${c.fault_affected ? '<span class="pill pill-err" style="margin-left:4px">⚡ 命中故障链路</span>' : ""}
            ${c.rerouted ? '<span class="pill pill-warn" style="margin-left:4px">↪ 中途重路由</span>' : ""}
          </span>
          <span id="ct-flow-state-counts"></span>
        </div>

        <div class="comm-viz-summary">
          <span class="comm-viz-chip">迭代 <strong>Iter ${c.iteration}</strong>${c.workload_id ? ` (${escapeHtml(c.workload_id)})` : ""}</span>
          <span class="comm-viz-chip">参与节点 <strong>{${visibleCommRanks(c).map(commEndpoint).join(", ")}}</strong></span>
          <span class="comm-viz-chip">通信大小 <strong>${formatBytes(c.comm_size_bytes)}</strong> (总发送 ${formatBytes(c.total_wire_bytes)})</span>
          ${kvDisplayRoute(c) ? '<span class="comm-viz-chip">耗时、速率和故障均取自原始记录</span>' : ""}
          <span class="comm-viz-chip">仿真起止 <strong>${formatMsExact(c.start_ns)} ~ ${formatMsExact(c.end_ns)}</strong></span>
          <span class="comm-viz-chip">耗时 <strong>${formatNs(c.duration_ns)}</strong></span>
          <span class="comm-viz-chip">入口到达差 (Skew) <strong>${formatNs(c.skew_ns)}</strong></span>
          <span class="comm-viz-chip">最大 Slowdown <strong class="${c.max_slowdown >= 2 ? "comm-slowdown-high" : ""}">${Number(c.max_slowdown || 1).toFixed(2)}×</strong></span>
          ${detail.nccl_meta ? `<span class="comm-viz-chip">NCCL <strong>${escapeHtml(detail.nccl_meta.choice || detail.nccl_meta.algo)} · ${detail.nccl_meta.channels} ch</strong></span>` : ""}
        </div>

        <div class="comm-viz-controls" style="margin:4px 0">
          <button id="ct-btn-play-steps" class="btn btn-secondary btn-sm">${ct.stepPlaying ? "⏸ 暂停步骤" : "▶ 逐步回放内部顺序"}</button>
          <div class="ct-step-pills" id="ct-step-pills" style="margin:0">${stepPillsHtml}</div>
        </div>

        <div class="ct-pane" style="margin-top:6px">
          <div class="ct-micro-head" style="margin-bottom:4px">
            <span><strong>Rank 时序泳道 &amp; 内部微时间轴：</strong><span id="ct-micro-label" class="comm-viz-time"></span></span>
            <span class="muted" style="font-size:11px">拖动图中黄线或其底部滑块，即可对标时间轴查看任意时刻各流的「传输中 / 已完成 / 待触发」状态</span>
          </div>
          <div id="ct-swimlane-svg"></div>
        </div>

        <h4 style="margin:8px 0 6px;font-size:13px">本次集合通信的各流状态（共 ${getCollectiveConcreteFlows(detail).length} 条具体流）</h4>
        <div class="comm-events-wrap" style="max-height:260px;margin-top:0">
          <table class="data-table">
            <thead>
              <tr>
                <th>流状态</th>
                <th>顺序 (Phase · Step)</th>
                <th>具体流 (源:端口 → 目的)</th>
                <th>${kvDisplayRoute(c) ? "对端映射路径（示意）" : "记录的逐跳路径"}</th>
                <th>大小</th>
                <th>起止 (+相对时刻)</th>
                <th>FCT / 理想</th>
                <th>Slowdown / 故障</th>
              </tr>
            </thead>
            <tbody id="ct-flows-tbody"></tbody>
          </table>
        </div>
        <div id="ct-rate-box" class="ct-rate-box hidden"></div>
      </div>
    `;

    // Wire step pills & step-order playback
    insp.querySelectorAll("[data-skey]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopCommPlayback();
        ct.activeStepKey = btn.dataset.skey;
        if (ct.activeStepKey !== "ALL") {
          const found = stepKeys.find((s) => s.key === ct.activeStepKey);
          if (found) ct.microCursorNs = Math.round((found.start_ns + found.end_ns) / 2);
        }
        renderCollectiveInspectorDynamic();
      });
    });

    $("#ct-btn-play-steps").addEventListener("click", () => {
      if (ct.stepPlaying) {
        stopCommPlayback();
        return;
      }
      if (stepKeys.length === 0) return;
      stopCommPlayback();
      ct.stepPlaying = true;
      $("#ct-btn-play-steps").textContent = "⏸ 暂停步骤";
      let pos = stepKeys.findIndex((s) => s.key === ct.activeStepKey);
      const advance = () => {
        pos += 1;
        if (pos >= stepKeys.length) {
          stopCommPlayback();
          return;
        }
        ct.activeStepKey = stepKeys[pos].key;
        ct.microCursorNs = Math.round((stepKeys[pos].start_ns + stepKeys[pos].end_ns) / 2);
        renderCollectiveInspectorDynamic();
      };
      advance();
      ct.stepTimer = setInterval(advance, 850);
    });

    renderCollectiveInspectorDynamic();
  }

  function renderCollectiveInspectorDynamic() {
    const ct = state.commTrace;
    const detail = ct.detail;
    if (!detail) return;
    const c = detail.collective;
    const route = kvDisplayRoute(c);
    const recordedFlows = getCollectiveConcreteFlows(detail);
    const allFlows = route ? recordedFlows.map((flow) => kvPlayback.flowView(flow, route)) : recordedFlows;
    const visFlows = ct.activeStepKey === "ALL"
      ? allFlows
      : allFlows.filter((fl) => `${fl.phase_idx}:${fl.step_idx}` === ct.activeStepKey);

    // Sync step pills active class
    $$("#ct-step-pills [data-skey]").forEach((b) => {
      b.classList.toggle("active", b.dataset.skey === ct.activeStepKey);
    });

    // Sync micro-timeline label
    const cursor = ct.microCursorNs != null ? ct.microCursorNs : c.start_ns;
    const relNs = Math.max(0, cursor - c.start_ns);
    const lbl = $("#ct-micro-label");
    if (lbl) lbl.textContent = `${formatMsExact(cursor)} (+${formatNs(relNs)} / ${formatNs(c.duration_ns)})`;

    let nInflight = 0, nDone = 0, nPending = 0;
    const flowStates = new Map();
    for (const fl of visFlows) {
      let st = "inflight";
      if (cursor < fl.start_ns) { st = "pending"; nPending += 1; }
      else if (cursor > fl.end_ns) { st = "done"; nDone += 1; }
      else { st = "inflight"; nInflight += 1; }
      flowStates.set(fl.sf_id, st);
    }
    const cntSpan = $("#ct-flow-state-counts");
    if (cntSpan) {
      cntSpan.innerHTML =
        `<span class="ct-state-badge ct-st-inflight">🟢 传输中 ${nInflight}</span> ` +
        `<span class="ct-state-badge ct-st-done">🔵 已完成 ${nDone}</span> ` +
        `<span class="ct-state-badge ct-st-pending">⚪ 待触发 ${nPending}</span>`;
    }

    renderCollectiveTopoSvg(visFlows, flowStates);
    renderCollectiveSwimlaneSvg(visFlows, flowStates, cursor);
    renderCollectiveFlowsTable(visFlows, flowStates);
  }

  function renderCollectiveTopoSvg(visFlows, flowStates) {
    const ct = state.commTrace;
    const layout = ct.layout;
    const detail = ct.detail;
    const wrap = $("#ct-topo-svg");
    if (!wrap || !layout || !detail) return;

    const c = detail.collective;
    const partRanks = new Set(visibleCommRanks(c));
    const route = kvDisplayRoute(c);

    // Aggregate bytes/flows on each undirected physical edge from visible flows
    const edgeStats = new Map();
    const touchedSwitches = new Set();
    const selFlow = ct.selectedSfId != null ? visFlows.find((f) => f.sf_id === ct.selectedSfId) : null;
    const selEdges = new Set();
    const selRerouteEdges = new Set();

    const addHopsToSet = (pathStr, set) => {
      const hops = (pathStr || "").split(">").filter((x) => /^\d+$/.test(x)).map(Number);
      for (let i = 0; i < hops.length - 1; i++) {
        set.add(`${Math.min(hops[i], hops[i + 1])}-${Math.max(hops[i], hops[i + 1])}`);
      }
    };
    if (selFlow) {
      addHopsToSet(selFlow.path_start, selEdges);
      if (selFlow.rerouted && !selFlow.projected) addHopsToSet(selFlow.path_end, selRerouteEdges);
    }

    for (const fl of visFlows) {
      const st = flowStates.get(fl.sf_id) || "inflight";
      const hops = fl.hops || [];
      for (let i = 0; i < hops.length; i++) {
        if (layout.switchSet.has(hops[i])) touchedSwitches.add(hops[i]);
        if (i < hops.length - 1) {
          const k = `${Math.min(hops[i], hops[i + 1])}-${Math.max(hops[i], hops[i + 1])}`;
          const cur = edgeStats.get(k) || { bytes: 0, flows: 0, inflight: 0, fault: false, rerouted: false };
          cur.bytes += fl.size_bytes;
          cur.flows += 1;
          if (st === "inflight") cur.inflight += 1;
          if (fl.fault_hit && !fl.projected) cur.fault = true;
          if (fl.rerouted && !fl.projected) cur.rerouted = true;
          edgeStats.set(k, cur);
        }
      }
    }

    const { svgW, svgH, pos, nodeBoxes, switches, switchSet, nvSwitches, supernodeSwitches, spineSwitches, links, gpus } = layout;
    const maxEdgeBytes = Math.max(1, ...Array.from(edgeStats.values()).map((e) => e.bytes));

    const svgParts = [
      `<defs>
        <marker id="ct-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#2ecc71"/></marker>
        <marker id="ct-arr-gold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#fbbf24"/></marker>
        <marker id="ct-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#ef4444"/></marker>
        <marker id="ct-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#4f8cff"/></marker>
      </defs>`,
    ];

    // Node boxes
    for (const nb of nodeBoxes) {
      svgParts.push(
        `<rect x="${nb.x}" y="${nb.y}" width="${nb.w}" height="${nb.h}" rx="8" fill="var(--row-hover)" stroke="var(--border)" stroke-width="1" stroke-dasharray="4 3" />`,
        `<text x="${nb.x + 8}" y="${nb.y + nb.h - 6}" fill="var(--muted)" font-size="10.5">${escapeHtml(nb.label)}</text>`
      );
    }

    // Physical links (uniform clean stroke hierarchy: idle 1.2px, active 2.2px, fault 2.6px, selected 3.0px)
    links.forEach((lk) => {
      const s = Number(lk.src), d = Number(lk.dst);
      const ps = pos.get(s), pd = pos.get(d);
      if (!ps || !pd) return;
      const k = `${Math.min(s, d)}-${Math.max(s, d)}`;
      const es = edgeStats.get(k);
      const isSel = selEdges.has(k);
      const isReroute = selRerouteEdges.has(k) && !isSel;
      const isUsed = Boolean(es);
      const stroke = isSel ? "#fbbf24"
        : isReroute ? "#f59e0b"
        : (es && es.fault) ? "#ef4444"
        : (es && es.inflight > 0) ? "#2ecc71"
        : isUsed ? "#4f8cff" : "#94a3b8";
      const width = isSel ? 3.0 : isReroute ? 2.6 : (es && es.fault) ? 2.6 : isUsed ? 2.2 : 1.2;
      const opacity = (isSel || isReroute) ? 1.0 : isUsed ? (selFlow ? 0.3 : 0.88) : 0.2;
      const dash = isReroute ? 'stroke-dasharray="6 4"' : (es && es.fault) ? 'stroke-dasharray="5 3"' : "";
      const tip = es
        ? `物理链路 ${s} ↔ ${d} [${lk.link_class || "link"}] · ${route ? "映射流量" : "本次承载"} ${formatBytes(es.bytes)} (${es.flows} 条流，其中 ${es.inflight} 条传输中)${es.fault ? " · ⚡命中故障" : ""}`
        : `物理链路 ${s} ↔ ${d} [${lk.link_class || "link"}] · 本次集合通信未使用`;

      svgParts.push(
        `<g class="topo-edge-group" data-tip="${escapeHtml(tip)}">` +
          `<title>${escapeHtml(tip)}</title>` +
          `<line class="topo-edge-vis${es && es.fault ? " comm-link-fault" : ""}" x1="${ps.x}" y1="${ps.y}" x2="${pd.x}" y2="${pd.y}" stroke="${stroke}" stroke-width="${width}" stroke-linecap="round" opacity="${opacity}" ${dash} />` +
          `<line class="topo-edge-hit" x1="${ps.x}" y1="${ps.y}" x2="${pd.x}" y2="${pd.y}" />` +
        `</g>`
      );

      if (isUsed && !selFlow) {
        const mx = (ps.x + pd.x) / 2;
        const my = (ps.y + pd.y) / 2;
        const lbl = `${formatBytes(es.bytes)}`;
        svgParts.push(
          `<rect x="${mx - 24}" y="${my - 8}" width="48" height="16" rx="8" fill="var(--surface)" stroke="${stroke}" stroke-width="1" opacity="0.95" />`,
          `<text x="${mx}" y="${my + 3.2}" text-anchor="middle" fill="var(--text)" font-size="9" font-weight="600">${escapeHtml(lbl)}</text>`
        );
      }
    });

    // Draw directional hop polylines for in-flight flows (or selected flow!)
    const flowsToDraw = selFlow
      ? [selFlow]
      : visFlows.filter((fl) => flowStates.get(fl.sf_id) === "inflight").slice(0, 24);
    const activeDraw = flowsToDraw.length > 0 ? flowsToDraw : visFlows.slice(0, 12);

    activeDraw.forEach((fl, fi) => {
      const hops = fl.hops || [];
      if (hops.length < 2) return;
      const pts = hops.map((nid) => pos.get(nid));
      if (pts.length < 2 || pts.some((point) => !point)) return;
      const st = flowStates.get(fl.sf_id) || "inflight";
      const isSel = selFlow && fl.sf_id === selFlow.sf_id;
      const col = isSel ? "#fbbf24" : fl.fault_hit && !fl.projected ? "#ef4444" : st === "inflight" ? "#2ecc71" : "#4f8cff";
      const marker = isSel ? "url(#ct-arr-gold)" : fl.fault_hit && !fl.projected ? "url(#ct-arr-red)" : st === "inflight" ? "url(#ct-arr-green)" : "url(#ct-arr-blue)";
      const offset = ((fi % 2 === 0 ? 1 : -1) * (isSel ? 0 : 2.5));
      const dStr = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${(p.x + offset * 0.4).toFixed(1)} ${(p.y + offset).toFixed(1)}`).join(" ");
      svgParts.push(
        `<path class="comm-link-flow" d="${dStr}" fill="none" stroke="${col}" stroke-width="${isSel ? 2.4 : 1.8}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="6 16" marker-end="${marker}" opacity="0.92" />`
      );
    });

    // Switches
    for (const sw of switches) {
      const p = pos.get(sw);
      if (!p) continue;
      const isNv = nvSwitches.includes(sw);
      const isSuper = (supernodeSwitches || []).includes(sw);
      const isSpine = spineSwitches.includes(sw);
      const label = isNv ? `NVSw ${sw}` : isSuper ? `Supernode ${sw}` : isSpine ? `Spine ${sw}` : `Leaf ${sw}`;
      const used = touchedSwitches.has(sw);
      const border = isNv ? "#2ecc71" : isSuper ? "#a78bfa" : "#4f8cff";
      const boxW = isSuper ? 92 : 70;
      svgParts.push(
        `<rect x="${p.x - boxW / 2}" y="${p.y - 13}" width="${boxW}" height="26" rx="6" fill="var(--surface)" stroke="${border}" stroke-width="${used ? 1.8 : 1.1}" opacity="${used ? 1 : 0.35}" />`,
        `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="var(--text)" font-size="10.5" font-weight="600" opacity="${used ? 1 : 0.45}">${label}</text>`
      );
    }

    // GPUs
    for (const g of gpus) {
      const gid = Number(g.id);
      const p = pos.get(gid);
      if (!p) continue;
      const inGroup = partRanks.has(gid);
      const isSelEnd = selFlow && (selFlow.src === gid || selFlow.dst === gid);
      const stroke = isSelEnd ? "#fbbf24" : inGroup ? "#2ecc71" : "var(--border)";
      if (inGroup) {
        svgParts.push(`<circle cx="${p.x}" cy="${p.y}" r="17.5" fill="none" stroke="${stroke}" stroke-width="1.3" opacity="0.45" />`);
      }
      svgParts.push(
        `<circle cx="${p.x}" cy="${p.y}" r="14" fill="var(--surface-2)" stroke="${stroke}" stroke-width="${isSelEnd ? 2.4 : inGroup ? 1.8 : 1.1}" opacity="${inGroup ? 1 : 0.35}" />`,
        `<text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="var(--text)" font-size="10.5" font-weight="600" opacity="${inGroup ? 1 : 0.4}">${gid}</text>`
      );
    }

    wrap.innerHTML = `<svg viewBox="0 0 ${svgW} ${svgH}" style="width:100%;max-height:330px;height:auto" xmlns="http://www.w3.org/2000/svg">${svgParts.join("")}</svg>`;
    const hoverEl = $("#ct-topo-hover");
    wrap.querySelectorAll(".topo-edge-group").forEach((el) => {
      el.addEventListener("mouseenter", () => { if (hoverEl) hoverEl.textContent = el.dataset.tip || ""; });
      el.addEventListener("mouseleave", () => { if (hoverEl) hoverEl.textContent = "点击右侧泳道箭头或下方任意具体流，可锁定高亮其完整逐跳路径与实时速率"; });
    });
  }

  function renderCollectiveSwimlaneSvg(visFlows, flowStates, cursorNs) {
    const ct = state.commTrace;
    const detail = ct.detail;
    const wrap = $("#ct-swimlane-svg");
    if (!wrap || !detail) return;

    const c = detail.collective;
    const route = kvDisplayRoute(c);
    const ranks = route
      ? [...new Set([...visibleCommRanks(c), ...visFlows.flatMap((flow) => [flow.src, flow.dst])])]
      : visibleCommRanks(c);
    const W = 540;
    const padL = 56, padR = 16, padT = 36, padB = 26;
    const axisW = W - padL - padR;
    const laneH = Math.max(30, Math.min(48, Math.floor(240 / Math.max(1, ranks.length))));
    const H = padT + laneH * Math.max(1, ranks.length) + padB;
    const spanNs = Math.max(1, c.end_ns - c.start_ns);
    const xOf = (t) => padL + ((Math.max(c.start_ns, Math.min(c.end_ns, t)) - c.start_ns) / spanNs) * axisW;
    const yOfRank = new Map();
    ranks.forEach((r, i) => yOfRank.set(r, padT + i * laneH + laneH / 2));
    const axisY = H - padB + 8;

    const parts = [
      `<defs>
        <marker id="sw-arr-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#2ecc71"/></marker>
        <marker id="sw-arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#4f8cff"/></marker>
        <marker id="sw-arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#ef4444"/></marker>
        <marker id="sw-arr-gold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/></marker>
        <marker id="sw-arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#94a3b8"/></marker>
      </defs>`,
    ];

    // Interactive background hit area for scrubbing along the actual time axis
    parts.push(
      `<rect data-sw-scrub="1" x="${padL}" y="0" width="${axisW}" height="${H}" fill="transparent" style="cursor:ew-resize" />`
    );

    // Time ticks (top labels + vertical dashed gridlines)
    for (let k = 0; k <= 4; k++) {
      const t = c.start_ns + (spanNs * k) / 4;
      const x = xOf(t);
      parts.push(
        `<line x1="${x.toFixed(1)}" y1="${padT - 4}" x2="${x.toFixed(1)}" y2="${axisY}" stroke="var(--border)" stroke-dasharray="2 3" pointer-events="none" />`,
        `<text x="${x.toFixed(1)}" y="12" text-anchor="middle" fill="var(--muted)" font-size="9.5" pointer-events="none">+${formatNs(t - c.start_ns)}</text>`
      );
    }

    // Rank lanes + entry/exit bars (shows compute skew!)
    const rankTimings = c.rank_timings || {};
    ranks.forEach((r) => {
      const y = yOfRank.get(r);
      parts.push(
        `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="var(--text)" font-size="11" font-weight="600" pointer-events="none">${commEndpoint(r)}</text>`,
        `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-width="1" pointer-events="none" />`
      );
      const rt = rankTimings[route && r === route.dst ? route.shadow : r];
      if (Array.isArray(rt) && rt.length === 2) {
        const x1 = xOf(rt[0]), x2 = xOf(rt[1]);
        parts.push(`<rect x="${x1.toFixed(1)}" y="${(y - 5).toFixed(1)}" width="${Math.max(2, x2 - x1).toFixed(1)}" height="10" rx="3" fill="rgba(79,140,255,0.16)" stroke="rgba(79,140,255,0.4)" pointer-events="none" />`);
      }
    });

    // Concrete flows as diagonal arrows
    visFlows.slice(0, 120).forEach((fl) => {
      const y1 = yOfRank.get(fl.src);
      const y2 = yOfRank.get(fl.dst);
      if (y1 == null || y2 == null) return;
      const x1 = xOf(fl.start_ns);
      const x2 = xOf(fl.end_ns);
      const st = flowStates.get(fl.sf_id) || "inflight";
      const isSel = fl.sf_id === ct.selectedSfId;
      const col = isSel ? "#fbbf24" : fl.fault_hit && !fl.projected ? "#ef4444" : st === "inflight" ? "#2ecc71" : st === "done" ? "#4f8cff" : "#94a3b8";
      const mk = isSel ? "url(#sw-arr-gold)" : fl.fault_hit && !fl.projected ? "url(#sw-arr-red)" : st === "inflight" ? "url(#sw-arr-green)" : st === "done" ? "url(#sw-arr-blue)" : "url(#sw-arr-gray)";
      const tip = `流 #${fl.sf_id} (sport=${fl.sport}): ${commEndpoint(fl.src)}→${commEndpoint(fl.dst)} | ${formatBytes(fl.size_bytes)} | FCT ${formatNs(fl.fct_ns)} | 路径 ${commPath(fl.path_start)}`;
      parts.push(
        `<g class="topo-edge-group" data-sfid="${fl.sf_id}">` +
          `<title>${escapeHtml(tip)}</title>` +
          `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${Math.max(x1 + 3, x2).toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${col}" stroke-width="${isSel ? 3.2 : st === "inflight" ? 2.2 : 1.5}" opacity="${st === "pending" ? 0.45 : 0.92}" marker-end="${mk}" />` +
          `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${Math.max(x1 + 3, x2).toFixed(1)}" y2="${y2.toFixed(1)}" stroke="transparent" stroke-width="10" />` +
        `</g>`
      );
    });

    // Bottom interactive micro-timeline axis track aligned 1:1 with [padL, W - padR]
    const cx = xOf(cursorNs);
    const relLabel = `+${formatNs(Math.max(0, cursorNs - c.start_ns))}`;
    const tagW = Math.max(44, relLabel.length * 5.6 + 10);
    const tagX = Math.max(padL, Math.min(W - padR - tagW, cx - tagW / 2));
    parts.push(
      `<g data-sw-scrub="1" style="cursor:ew-resize">` +
        `<rect x="${padL}" y="${(axisY - 3).toFixed(1)}" width="${axisW}" height="6" rx="3" fill="rgba(148,163,184,0.38)" stroke="var(--border)" stroke-width="0.8" />` +
        `<rect x="${padL}" y="${(axisY - 3).toFixed(1)}" width="${Math.max(0, cx - padL).toFixed(1)}" height="6" rx="3" fill="#fbbf24" />` +
        `<line x1="${cx.toFixed(1)}" y1="${padT - 5}" x2="${cx.toFixed(1)}" y2="${axisY}" stroke="#fbbf24" stroke-width="2" />` +
        `<line x1="${cx.toFixed(1)}" y1="${padT - 5}" x2="${cx.toFixed(1)}" y2="${axisY}" stroke="transparent" stroke-width="14" />` +
        `<polygon points="${(cx - 5).toFixed(1)},${padT - 9} ${(cx + 5).toFixed(1)},${padT - 9} ${cx.toFixed(1)},${padT - 3}" fill="#fbbf24" />` +
        `<rect x="${(cx - 9).toFixed(1)}" y="${(axisY - 7).toFixed(1)}" width="18" height="14" rx="7" fill="#fbbf24" stroke="#0f172a" stroke-width="1.5" />` +
        `<line x1="${(cx - 2.5).toFixed(1)}" y1="${(axisY - 3).toFixed(1)}" x2="${(cx - 2.5).toFixed(1)}" y2="${(axisY + 3).toFixed(1)}" stroke="#0f172a" stroke-width="1.2" stroke-linecap="round" />` +
        `<line x1="${(cx + 2.5).toFixed(1)}" y1="${(axisY - 3).toFixed(1)}" x2="${(cx + 2.5).toFixed(1)}" y2="${(axisY + 3).toFixed(1)}" stroke="#0f172a" stroke-width="1.2" stroke-linecap="round" />` +
        `<rect x="${tagX.toFixed(1)}" y="${(padT - 21).toFixed(1)}" width="${tagW.toFixed(1)}" height="13" rx="3" fill="#fbbf24" />` +
        `<text x="${(tagX + tagW / 2).toFixed(1)}" y="${(padT - 11.5).toFixed(1)}" text-anchor="middle" fill="#0f172a" font-size="9" font-weight="700" pointer-events="none">${escapeHtml(relLabel)}</text>` +
      `</g>`
    );

    wrap.innerHTML = `<svg id="ct-swimlane-svg-el" viewBox="0 0 ${W} ${H}" style="width:100%;max-height:340px;height:auto;user-select:none;touch-action:none" xmlns="http://www.w3.org/2000/svg">${parts.join("")}</svg>`;

    const svgEl = wrap.querySelector("#ct-swimlane-svg-el");
    const updateCursorFromClientX = (clientX) => {
      const liveSvg = $("#ct-swimlane-svg-el");
      if (!liveSvg) return;
      let svgX;
      const ctm = liveSvg.getScreenCTM && liveSvg.getScreenCTM();
      if (ctm) {
        const pt = liveSvg.createSVGPoint();
        pt.x = clientX;
        pt.y = 0;
        svgX = pt.matrixTransform(ctm.inverse()).x;
      } else {
        const rect = liveSvg.getBoundingClientRect();
        svgX = ((clientX - rect.left) / Math.max(1, rect.width)) * W;
      }
      const frac = Math.max(0, Math.min(1, (svgX - padL) / axisW));
      ct.microCursorNs = Math.round(c.start_ns + frac * spanNs);
      renderCollectiveInspectorDynamic();
    };

    if (svgEl) {
      svgEl.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        const sfGroup = e.target.closest("[data-sfid]");
        const onScrub = e.target.closest("[data-sw-scrub]");
        if (!sfGroup && !onScrub) return;

        const startX = e.clientX;
        let dragged = false;

        if (!sfGroup) {
          stopCommPlayback();
          updateCursorFromClientX(e.clientX);
        }

        const onMove = (ev) => {
          if (!dragged && Math.abs(ev.clientX - startX) < 3) return;
          if (!dragged) {
            dragged = true;
            stopCommPlayback();
          }
          updateCursorFromClientX(ev.clientX);
        };
        const onUp = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          window.removeEventListener("pointercancel", onUp);
          if (!dragged && sfGroup) {
            selectConcreteFlow(Number(sfGroup.dataset.sfid));
          }
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
        window.addEventListener("pointercancel", onUp);
      });
    }
  }

  function renderCollectiveFlowsTable(visFlows, flowStates) {
    const ct = state.commTrace;
    const c = ct.detail?.collective;
    const tbody = $("#ct-flows-tbody");
    if (!tbody || !c) return;
    if (visFlows.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted" style="text-align:center;padding:10px">当前步骤无具体流记录</td></tr>`;
      return;
    }

    tbody.innerHTML = visFlows.map((fl) => {
      const st = flowStates.get(fl.sf_id) || "inflight";
      const stHtml = st === "inflight"
        ? `<span class="ct-state-badge ct-st-inflight">🟢 传输中</span>`
        : st === "done"
        ? `<span class="ct-state-badge ct-st-done">🔵 已完成</span>`
        : `<span class="ct-state-badge ct-st-pending">⚪ 待触发</span>`;
      const isSel = fl.sf_id === ct.selectedSfId ? " selected" : "";
      const legBadge = fl.leg === 1 ? ` <span class="comm-tag comm-tag-tp">PXN第1跳</span>`
        : fl.leg === 2 ? ` <span class="comm-tag comm-tag-dp">PXN第2跳</span>` : "";
      const phaseShort = (fl.phase_op || "").replace("REDUCE_SCATTER", "RS").replace("ALL_GATHER", "AG").replace("ALL_REDUCE", "AR").replace("ALL_TO_ALL", "A2A");
      const pathVis = commPath(fl.path_start) || (fl.projected ? "交换路径未知" : "");
      const rerouteVis = fl.rerouted && !fl.projected ? `<br/><small style="color:var(--warn)">↪ 重路由 → ${escapeHtml(commPath(fl.path_end))}</small>` : "";
      const sdCls = fl.slowdown >= 2.0 ? "comm-slowdown-high" : "";
      const fHit = fl.fault_hit ? ` <span class="comm-tag comm-tag-fault">⚡${escapeHtml(fl.fault_hit)}</span>` : "";
      const portTxt = fl.sport ? `:${fl.sport} → :${fl.dport}` : "";
      return `<tr class="comm-flow-row${isSel}" data-sfid="${fl.sf_id}">
        <td>${stHtml}</td>
        <td>P${fl.phase_idx} ${escapeHtml(phaseShort)} · Step ${fl.step_idx}${fl.nccl_fid >= 0 ? ` <small class="muted">fid=${fl.nccl_fid}</small>` : ""}</td>
        <td><strong>${commEndpoint(fl.src)} → ${commEndpoint(fl.dst)}</strong><small class="muted">${escapeHtml(portTxt)}</small>${legBadge}</td>
        <td><code>${escapeHtml(pathVis)}</code>${rerouteVis}</td>
        <td>${formatBytes(fl.size_bytes)}</td>
        <td>+${formatNs(Math.max(0, fl.start_ns - c.start_ns))} ~ +${formatNs(Math.max(0, fl.end_ns - c.start_ns))}</td>
        <td><strong>${formatNs(fl.fct_ns)}</strong>${fl.standalone_fct_ns ? ` <small class="muted">/ ${formatNs(fl.standalone_fct_ns)}</small>` : ""}</td>
        <td class="${sdCls}">${Number(fl.slowdown || 1).toFixed(2)}×${fHit}</td>
      </tr>`;
    }).join("");

    tbody.querySelectorAll("[data-sfid]").forEach((tr) => {
      tr.addEventListener("click", () => selectConcreteFlow(Number(tr.dataset.sfid)));
    });
  }

  async function selectConcreteFlow(sfId) {
    const ct = state.commTrace;
    if (ct.selectedSfId === sfId) {
      ct.selectedSfId = null;
      const rbox = $("#ct-rate-box");
      if (rbox) rbox.classList.add("hidden");
      renderCollectiveInspectorDynamic();
      return;
    }
    ct.selectedSfId = sfId;
    renderCollectiveInspectorDynamic();

    const flows = getCollectiveConcreteFlows(ct.detail);
    const recorded = flows.find((f) => f.sf_id === sfId);
    const fl = recorded && kvPlayback.flowView(recorded, kvDisplayRoute(ct.detail.collective));
    const rbox = $("#ct-rate-box");
    if (!fl || !rbox || !fl.sport) {
      if (rbox) rbox.classList.add("hidden");
      return;
    }
    rbox.classList.remove("hidden");
    rbox.innerHTML = `<div class="muted" style="font-size:12px">正在加载具体流 ${commEndpoint(fl.src)}:${fl.sport} → ${commEndpoint(fl.dst)} 的实时发送速率曲线...</div>`;
    try {
      const res = await api(
        `/api/runs/${encodeURIComponent(ct.runId)}/comm-trace/flow-rate?src=${recorded.src}&dst=${recorded.dst}&sport=${fl.sport}&start_ns=${fl.start_ns}&end_ns=${fl.end_ns}`
      );
      if (ct.selectedSfId !== sfId) return;
      const pts = res.points || [];
      if (pts.length === 0) {
        rbox.innerHTML = `<div class="muted" style="font-size:12px">具体流 ${commEndpoint(fl.src)}:${fl.sport} → ${commEndpoint(fl.dst)}（${formatBytes(fl.size_bytes)}，FCT ${formatNs(fl.fct_ns)}）：qp_rate.csv 中无采样点。</div>`;
        return;
      }
      const W = 720, H = 86, pL = 48, pR = 14, pT = 12, pB = 18;
      const t0 = pts[0].time_ns;
      const t1 = Math.max(t0 + 1, pts[pts.length - 1].time_ns);
      const maxR = Math.max(1, ...pts.map((p) => p.rate_gbps));
      const dPath = pts.map((p, i) => {
        const x = pL + ((p.time_ns - t0) / (t1 - t0)) * (W - pL - pR);
        const y = pT + (1 - p.rate_gbps / maxR) * (H - pT - pB);
        return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      }).join(" ");
      rbox.innerHTML = `
        <div class="ct-pane-title">
          <span>单流拥塞控制速率曲线：${commEndpoint(fl.src)}:${fl.sport} → ${commEndpoint(fl.dst)} (${escapeHtml(commPath(fl.path_start))})</span>
          <span>峰值 ${maxR.toFixed(1)} Gbps · ${pts.length} 个速率点</span>
        </div>
        <svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
          <line x1="${pL}" y1="${pT}" x2="${W - pR}" y2="${pT}" stroke="var(--border)" stroke-dasharray="2 3"/>
          <line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="var(--border)"/>
          <text x="${pL - 5}" y="${pT + 4}" text-anchor="end" fill="var(--muted)" font-size="9.5">${maxR.toFixed(0)}G</text>
          <text x="${pL - 5}" y="${H - pB + 3}" text-anchor="end" fill="var(--muted)" font-size="9.5">0G</text>
          <path d="${dPath}" fill="none" stroke="#fbbf24" stroke-width="2" />
          <text x="${pL}" y="${H - 4}" fill="var(--muted)" font-size="9.5">${formatMsExact(t0)}</text>
          <text x="${W - pR}" y="${H - 4}" text-anchor="end" fill="var(--muted)" font-size="9.5">${formatMsExact(t1)}</text>
        </svg>
      `;
    } catch (err) {
      rbox.innerHTML = `<div class="muted" style="font-size:12px">速率曲线加载失败：${escapeHtml(err.message)}</div>`;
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
      refreshRuns({ afterMutation: true });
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
        syncClusterHardwareDefaults(state.spec.cluster);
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
      syncClusterHardwareDefaults(state.spec.cluster);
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
      renderRunSettings(res);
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

    $("#cluster-dp-mode")?.addEventListener("change", (e) => {
      setClusterDpMode(e.target.value === "on");
      renderCluster();
      onSpecMutated();
    });

    $("#btn-add-node").addEventListener("click", () => {
      const defaultHw = state.catalog.hardware[0]?.name || "RTXPRO6000";
      const newInst = {
        model_name: state.catalog.models[0]?.id || "meta-llama/Llama-3.1-8B",
        hardware: defaultHw,
        num_npus: 1, tp_size: 1, pp_size: 1, ep_size: 1,
        pd_type: null,
      };
      if (isClusterDpEnabled()) newInst.dp_group = "A";
      applyHardwareDefaultsToInstance(newInst, { overwrite: true });
      state.spec.cluster.nodes.push({
        num_instances: 1,
        instances: [newInst],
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
    $("#ns3-comm-trace").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      ns3.config = ns3.config || {};
      if (e.target.value === "") delete ns3.config.ENABLE_COMM_TRACE;
      else ns3.config.ENABLE_COMM_TRACE = Number(e.target.value);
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
    $("#ns3-nccl").addEventListener("change", (e) => {
      const ns3 = ensureNs3();
      const val = e.target.value;
      if (!val) {
        delete ns3.nccl;
      } else {
        const prev = (ns3.nccl && typeof ns3.nccl === "object") ? { ...ns3.nccl } : {};
        if (val === "auto") prev.algo = "auto";
        else if (val === "ring") prev.algo = ["ring"];
        else if (val === "tree") prev.algo = ["tree", "ring"];
        else if (val === "nvls_tree") prev.algo = ["nvls_tree", "ring"];
        if (prev.pxn == null) prev.pxn = true;
        ns3.nccl = prev;
      }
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
        if (ns3.config.ENABLE_COMM_TRACE == null) ns3.config.ENABLE_COMM_TRACE = 2;
        ns3.dump_routes = true;
      }
      renderNetwork();
      renderCliFlags();
      onSpecMutated();
    });
    ["#autogen-mode", "#autogen-spines", "#autogen-nvlink-bw", "#autogen-rdma-bw", "#autogen-uplink-bw"].forEach((sel) => {
      const el = $(sel);
      if (el) el.addEventListener("input", updateAutogenRatioHint);
      if (el) el.addEventListener("change", updateAutogenRatioHint);
    });
    $("#btn-autogen-topo").addEventListener("click", () => {
      const generated = buildDefaultNs3ForCluster(state.spec.cluster, getAutogenOptions());
      const ns3 = ensureNs3();
      if (generated.switches !== undefined) ns3.switches = generated.switches;
      else delete ns3.switches;
      if (generated.links !== undefined) ns3.links = generated.links;
      else delete ns3.links;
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
        syncClusterHardwareDefaults(state.spec.cluster);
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
          syncClusterHardwareDefaults(state.spec.cluster);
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
        syncClusterHardwareDefaults(state.spec.cluster);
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
        await refreshRuns({ afterMutation: true });
        await selectRun(res.run_id);
      } catch (err) {
        alert(`提交仿真失败：${err.message}`);
      }
    });

    $("#btn-refresh-runs").addEventListener("click", () => {
      updateTaskPolling({ refreshNow: true });
      api("/api/settings").then(renderRunSettings).catch(console.error);
    });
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
    renderRunSettings(settings);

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

    syncClusterHardwareDefaults(state.spec.cluster);
    syncAllViews();
    // Restore last active tab (URL hash takes priority over localStorage)
    let savedTab = (window.location.hash || "").replace(/^#/, "");
    if (!savedTab) {
      try { savedTab = localStorage.getItem(TAB_KEY) || ""; } catch {}
    }
    if (savedTab && $(`.nav-item[data-tab="${savedTab}"]`)) {
      activateTab(savedTab);
    }
    if (state.activeTab !== "runs") refreshRuns(); // Populate the navigation badge once.
    if (savedTab === "runs") {
      let lastRun = "";
      try { lastRun = localStorage.getItem(SELECTED_RUN_KEY) || ""; } catch {}
      if (lastRun) {
        selectRun(lastRun).catch(() => {});
      }
    }

    document.addEventListener("visibilitychange", () => {
      updateTaskPolling({ refreshNow: !document.hidden });
    });
    setInterval(() => {
      document.querySelectorAll("strong[data-running-start]").forEach((el) => {
        el.textContent = formatDuration(el.dataset.runningStart, null, "running");
      });
    }, 1000);
  }

  // =========================================================================
  // Profiler Inventory, Acquisition Config, SSH Probe & Job Queue
  // =========================================================================
  const profState = {
    inventory: null,
    sshTargets: [],
    selectedJobId: null,
    logES: null,
    lastActiveCount: 0,
    initialized: false,
  };

  const PROF_STATUS_ZH = {
    queued: "排队中",
    running: "采集中",
    syncing: "回传中",
    succeeded: "已完成",
    failed: "失败",
    cancelled: "已取消",
  };

  function collectProfilerSpec() {
    const cmd = $("#prof-cmd").value;
    const execMode = $("#prof-exec-mode").value;
    const spec = {
      cmd,
      model: $("#prof-model").value,
      hardware: ($("#prof-hardware").value || "").trim(),
      tp: ($("#prof-tp").value || "").trim(),
      tp_refresh: parseInt($("#prof-tp-refresh").value, 10) || 1,
      group: $("#prof-slice-group").value,
      hw_npus: parseInt($("#prof-hw-npus").value, 10) || 2,
      variant: ($("#prof-variant").value || "").trim() || null,
      dp_degrees: ($("#prof-dp").value || "").trim() || null,
      ep_degrees: ($("#prof-ep").value || "").trim() || null,
      max_model_len: parseInt($("#prof-max-model-len").value, 10) || null,
      max_num_batched_tokens: parseInt($("#prof-max-batched").value, 10) || null,
      max_num_seqs: parseInt($("#prof-max-seqs").value, 10) || null,
      gpu_memory_utilization: parseFloat($("#prof-gpu-util").value) || null,
      profile_mtp: Boolean($("#prof-mtp").checked),
      exec: {
        mode: execMode,
        gpu_devices: ($("#prof-gpu-devices").value || "").trim(),
        docker_image: ($("#prof-docker-image").value || "").trim() || "vllm/vllm-openai:v0.35.0",
        hf_token: ($("#prof-hf-token").value || "").trim(),
        ssh_target: ($("#prof-ssh-target").value || "").trim(),
        ssh_port: parseInt($("#prof-ssh-port").value, 10) || 22,
        ssh_key: ($("#prof-ssh-key")?.value || "").trim(),
        ssh_password: ($("#prof-ssh-password")?.value || "").trim(),
        remote_repo: ($("#prof-ssh-repo").value || "").trim(),
        remote_runtime: $("#prof-ssh-docker").value,
        remote_sudo: execMode === "ssh" && $("#prof-ssh-sudo").checked,
        auto_rsync: Boolean($("#prof-ssh-rsync").checked),
      },
    };
    return spec;
  }

  function updateProfilerFormVisibility() {
    const cmd = $("#prof-cmd").value;
    const mode = $("#prof-exec-mode").value;
    const needsGpu = !["refit-skew", "plan-skew"].includes(cmd);

    $("#prof-field-model").classList.toggle("hidden", cmd === "hardware");
    $("#prof-field-tp").classList.toggle("hidden", cmd === "hardware");
    $("#prof-slice-row").classList.toggle("hidden", cmd !== "slice");
    $("#prof-hw-row").classList.toggle("hidden", cmd !== "hardware");

    $("#prof-field-gpus").classList.toggle("hidden", !needsGpu);
    const sshRuntime = $("#prof-ssh-docker").value;
    const usesContainer = (mode === "docker" || mode === "nerdctl") || (mode === "ssh" && (sshRuntime === "docker" || sshRuntime === "nerdctl"));
    $("#prof-field-docker-img").classList.toggle("hidden", !usesContainer);
    $("#prof-field-hf-token").classList.toggle("hidden", mode === "ssh" || !needsGpu);
    $("#prof-ssh-panel").classList.toggle("hidden", mode !== "ssh");
  }

  async function refreshProfilerCommandPreview() {
    updateProfilerFormVisibility();
    const spec = collectProfilerSpec();
    const errBox = $("#prof-form-errors");
    const pre = $("#prof-cmd-preview");
    try {
      const res = await api("/api/profiler/command", {
        method: "POST",
        body: JSON.stringify(spec),
      });
      if (res.errors && res.errors.length) {
        errBox.classList.remove("hidden");
        errBox.innerHTML = `<strong>参数提示</strong><ul>${res.errors.map((e) => `<li>${escapeHtml(e)}</li>`).join("")}</ul>`;
      } else {
        errBox.classList.add("hidden");
      }
      let txt = res.display_shell || res.profiler_cmd || "";
      if (res.display_rsync) {
        txt += `\n# 采集完成后自动同步命令：\n${res.display_rsync}`;
      }
      pre.textContent = txt;
    } catch (err) {
      pre.textContent = `# 命令预览异常：${err.message}`;
    }
  }

  function prefillProfilerForm(opts) {
    if (opts.cmd) $("#prof-cmd").value = opts.cmd;
    if (opts.model) $("#prof-model").value = opts.model;
    if (opts.hardware) $("#prof-hardware").value = opts.hardware;
    if (opts.tp) $("#prof-tp").value = opts.tp;
    if (opts.variant != null) $("#prof-variant").value = opts.variant;
    refreshProfilerCommandPreview();
    $("#prof-form-card")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderProfilerInventory() {
    const inv = profState.inventory;
    if (!inv) return;

    // 1. Environment banner
    const env = inv.env || {};
    const banner = $("#prof-env-banner");
    if (banner) {
      if (env.has_gpu) {
        banner.className = "banner banner-ok";
        banner.innerHTML = `<strong>本机 GPU 可用</strong>：检测到 ${env.gpus.length} 张 GPU（${escapeHtml(env.gpus[0] || "")}）${env.has_docker ? ` · ${escapeHtml(env.docker_version)}` : ""}`;
      } else {
        banner.className = "banner banner-warn";
        banner.innerHTML = `<strong>当前宿主环境未检测到 NVIDIA GPU</strong>（无 <code>nvidia-smi</code>）：本机仅支持执行 <code>refit-skew</code> / <code>plan-skew</code> 等离线任务；如需执行 GPU 采集，请切换至 <strong>远程 SSH GPU 节点</strong> 执行并自动同步，或通过右上角导入离线性能包。`;
      }
    }

    // 2. Hardware cards
    const cardsEl = $("#prof-hw-cards");
    const hwCards = inv.hardware_cards || [];
    cardsEl.innerHTML = hwCards.length
      ? hwCards.map((hw) => {
          const mem = hw.npu_mem || {};
          const memStr = mem.mem_size != null ? `${mem.mem_size} GB · ${mem.mem_bw ?? "?"} GB/s` : "未配置";
          const synTag = hw.synthetic_models > 0 ? `<span class="prof-tag prof-tag-warn">合成 ${hw.synthetic_models}</span>` : "";
          const hwYamlTag = hw.has_hardware_yaml
            ? `<span class="prof-tag prof-tag-ok">hardware.yaml ✓</span>`
            : `<span class="prof-tag prof-tag-warn">缺 hardware.yaml</span>`;
          return `
            <div class="prof-hw-card">
              <h4><span>${escapeHtml(hw.name)}</span>${hwYamlTag}</h4>
              <div class="muted" style="font-size:12px">显存规格：${escapeHtml(memStr)}</div>
              <div style="font-size:12px">
                <span class="prof-tag prof-tag-ok">实测 ${hw.measured_models} 模型</span>
                ${synTag}
                <span class="muted">${formatBytes(hw.total_bytes || 0)}</span>
              </div>
              <div class="actions" style="margin-top:4px">
                <button class="btn btn-ghost btn-sm" data-hw-act="filter" data-hw="${escapeHtml(hw.name)}">查看模型</button>
                <a class="btn btn-ghost btn-sm" style="text-decoration:none" href="/api/profiler/export?hardware=${encodeURIComponent(hw.name)}">导出整包</a>
              </div>
            </div>
          `;
        }).join("")
      : `<div class="muted">profiler/perf/ 下暂无硬件目录</div>`;

    cardsEl.querySelectorAll('[data-hw-act="filter"]').forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#prof-filter-hw").value = btn.dataset.hw;
        renderProfilerMatrix();
      });
    });

    // Populate filter & form selects (preserve current selections)
    const hwFilter = $("#prof-filter-hw");
    const prevHwFilter = hwFilter.value;
    hwFilter.innerHTML = `<option value="ALL">全部硬件 (${hwCards.length})</option>` +
      hwCards.map((h) => `<option value="${escapeHtml(h.name)}">${escapeHtml(h.name)}</option>`).join("");
    if (prevHwFilter && Array.from(hwFilter.options).some((o) => o.value === prevHwFilter)) {
      hwFilter.value = prevHwFilter;
    }

    const hwList = $("#prof-hw-datalist");
    hwList.innerHTML = hwCards.map((h) => `<option value="${escapeHtml(h.name)}"></option>`).join("");
    if (!$("#prof-hardware").value && hwCards.length) {
      $("#prof-hardware").value = hwCards[0].name;
    }

    const keyList = $("#prof-ssh-key-list");
    if (keyList) {
      keyList.innerHTML = (env.ssh_keys || []).map((k) => `<option value="${escapeHtml(k)}"></option>`).join("");
    }

    const modelSel = $("#prof-model");
    const prevModel = modelSel.value;
    modelSel.innerHTML = (inv.models || []).map((m) =>
      `<option value="${escapeHtml(m.id)}">${escapeHtml(m.id)}${m.is_moe ? " [MoE]" : ""}${m.has_architecture_yaml ? "" : " (缺架构YAML)"}</option>`
    ).join("");
    if (prevModel && Array.from(modelSel.options).some((o) => o.value === prevModel)) {
      modelSel.value = prevModel;
    }

    renderProfilerMatrix();
  }

  function renderProfilerMatrix() {
    const inv = profState.inventory;
    if (!inv) return;
    const hwFilter = $("#prof-filter-hw").value || "ALL";
    const statusFilter = $("#prof-filter-status").value || "all";
    const q = ($("#prof-filter-q").value || "").trim().toLowerCase();

    const bundleMap = new Map();
    for (const b of inv.bundles || []) {
      const k = `${b.hardware}::${b.model}`;
      if (!bundleMap.has(k)) bundleMap.set(k, []);
      bundleMap.get(k).push(b);
    }

    const hws = hwFilter === "ALL" ? (inv.hardware_cards || []).map((h) => h.name) : [hwFilter];
    const rowsHtml = [];
    for (const hw of hws) {
      for (const m of inv.models || []) {
        if (q && !m.id.toLowerCase().includes(q) && !(m.model_type || "").toLowerCase().includes(q)) {
          continue;
        }
        const blist = bundleMap.get(`${hw}::${m.id}`) || [];
        const present = blist.length > 0;
        const onlySynth = present && blist.every((b) => b.synthetic);
        if (statusFilter === "present" && !present) continue;
        if (statusFilter === "missing" && present) continue;
        if (statusFilter === "synthetic" && !onlySynth) continue;

        const archBadge = m.has_architecture_yaml
          ? `<span class="prof-tag prof-tag-ok">${escapeHtml(m.model_type || "ok")}</span>`
          : `<span class="prof-tag prof-tag-warn">缺 YAML</span>`;

        if (!present) {
          rowsHtml.push(`
            <tr>
              <td><strong>${escapeHtml(hw)}</strong></td>
              <td><code>${escapeHtml(m.id)}</code>${m.is_moe ? ' <span class="prof-tag">MoE</span>' : ""}</td>
              <td>${archBadge}</td>
              <td><span class="pill pill-muted">未采集</span></td>
              <td class="muted">—</td>
              <td class="muted">—</td>
              <td class="muted">—</td>
              <td class="actions">
                <button class="btn btn-primary btn-sm" data-pm-act="profile" data-hw="${escapeHtml(hw)}" data-model="${escapeHtml(m.id)}">启动采集</button>
                <button class="btn btn-ghost btn-sm" data-pm-act="coverage" data-hw="${escapeHtml(hw)}" data-model="${escapeHtml(m.id)}">覆盖率检测</button>
              </td>
            </tr>
          `);
        } else {
          for (const b of blist) {
            const srcPill = b.synthetic
              ? `<span class="pill pill-warn" title="${escapeHtml(b.note)}">合成占位</span>`
              : `<span class="pill pill-ok">Kineto 实测</span>`;
            const tps = (b.tp_degrees || []).map((t) => `<span class="prof-tag">tp${t}</span>`).join("") || "—";
            const cats = (b.categories || []).map((c) => `<span class="prof-tag">${escapeHtml(c)}</span>`).join("") || "—";
            const metaLine = [formatBytes(b.size_bytes || 0), b.profiled_at ? b.profiled_at.slice(0, 10) : ""].filter(Boolean).join(" · ");
            rowsHtml.push(`
              <tr>
                <td><strong>${escapeHtml(hw)}</strong></td>
                <td><code>${escapeHtml(m.id)}</code></td>
                <td>${archBadge}</td>
                <td>${srcPill} <span class="prof-tag">${escapeHtml(b.variant)}</span></td>
                <td>${tps}</td>
                <td>${cats}</td>
                <td class="muted" style="font-size:12px">${escapeHtml(metaLine)}</td>
                <td class="actions">
                  <button class="btn btn-secondary btn-sm" data-pm-act="profile" data-hw="${escapeHtml(hw)}" data-model="${escapeHtml(m.id)}" data-variant="${escapeHtml(b.variant)}">增量采集</button>
                  ${b.has_skew_csv ? `<button class="btn btn-ghost btn-sm" data-pm-act="refit" data-hw="${escapeHtml(hw)}" data-model="${escapeHtml(m.id)}" data-variant="${escapeHtml(b.variant)}">重新拟合 Skew</button>` : ""}
                  <a class="btn btn-ghost btn-sm" style="text-decoration:none" href="/api/profiler/export?hardware=${encodeURIComponent(hw)}&model=${encodeURIComponent(m.id)}">导出</a>
                </td>
              </tr>
            `);
          }
        }
      }
    }

    const tbody = $("#prof-matrix-body");
    tbody.innerHTML = rowsHtml.length
      ? rowsHtml.join("")
      : `<tr><td colspan="8" class="muted" style="text-align:center;padding:16px">当前筛选条件下无匹配项</td></tr>`;

    tbody.querySelectorAll("[data-pm-act]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.pmAct;
        const hw = btn.dataset.hw;
        const model = btn.dataset.model;
        const variant = btn.dataset.variant || "";
        if (act === "refit") {
          prefillProfilerForm({ cmd: "refit-skew", hardware: hw, model, variant });
        } else if (act === "coverage") {
          prefillProfilerForm({ cmd: "coverage", hardware: hw, model, variant });
        } else {
          prefillProfilerForm({ cmd: "profile", hardware: hw, model, variant });
        }
      });
    });
  }

  async function refreshProfilerInventory() {
    try {
      profState.inventory = await api("/api/profiler/inventory");
      renderProfilerInventory();
      refreshProfilerCommandPreview();
    } catch (err) {
      console.error("Failed to load profiler inventory:", err);
    }
  }

  async function refreshSshTargets() {
    try {
      profState.sshTargets = await api("/api/profiler/ssh-targets");
      const sel = $("#prof-ssh-saved");
      if (!sel) return;
      sel.innerHTML = `<option value="">-- 手动填写 --</option>` +
        profState.sshTargets.map((t, i) => {
          const hint = t.ssh_host_hint && t.ssh_host_hint !== t.ssh_target ? `${t.ssh_target} → ${t.ssh_host_hint}` : t.ssh_target;
          return `<option value="${i}">${escapeHtml(t.label || t.ssh_target)} (${escapeHtml(hint)})</option>`;
        }).join("");
    } catch {}
  }

  function closeProfilerLogStream() {
    if (profState.logES) {
      profState.logES.close();
      profState.logES = null;
    }
  }

  function selectProfilerJob(job) {
    profState.selectedJobId = job.job_id;
    closeProfilerLogStream();
    $("#prof-log-title").textContent = `日志：${job.name} (${job.job_id})`;
    const st = $("#prof-log-status");
    st.textContent = PROF_STATUS_ZH[job.status] || job.status;
    st.className = "pill " + (job.status === "succeeded" ? "pill-ok"
      : job.status === "failed" ? "pill-err"
      : (job.status === "running" || job.status === "syncing" || job.status === "queued") ? "pill-warn" : "pill-muted");

    const logEl = $("#prof-log-view");
    logEl.textContent = "";
    const es = new EventSource(`/api/profiler/jobs/${encodeURIComponent(job.job_id)}/stream`);
    profState.logES = es;
    es.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.text) {
          logEl.textContent += msg.text;
          logEl.scrollTop = logEl.scrollHeight;
        }
      } catch {}
    };
    es.addEventListener("done", () => {
      closeProfilerLogStream();
      refreshProfilerJobs({ afterMutation: true });
    });
    es.onerror = () => {
      closeProfilerLogStream();
    };
  }

  const refreshProfilerJobs = coalesceListRefresh(loadProfilerJobs);

  async function loadProfilerJobs() {
    try {
      const jobs = await api("/api/profiler/jobs");
      const activeCount = jobs.filter((j) => ["queued", "running", "syncing"].includes(j.status)).length;
      const badge = $("#profiler-badge");
      if (badge) {
        badge.textContent = String(activeCount);
        badge.classList.toggle("hidden", activeCount === 0);
      }

      // If an active profiler job just finished, refresh inventory + simulator hardware catalog!
      if (profState.lastActiveCount > 0 && activeCount < profState.lastActiveCount) {
        refreshProfilerInventory();
        api("/api/hardware").then((hws) => {
          state.catalog.hardware = hws;
          renderCluster();
        }).catch(() => {});
      }
      const countChanged = activeCount !== profState.lastActiveCount;
      profState.lastActiveCount = activeCount;
      if (countChanged && state.activeTab === "profiler") updateTaskPolling();

      const tbody = $("#prof-jobs-body");
      if (!tbody) return;
      tbody.innerHTML = "";
      if (!jobs.length) {
        tbody.innerHTML = `<tr><td colspan="5" class="muted" style="text-align:center;padding:16px">暂无采集任务</td></tr>`;
        return;
      }

      for (const j of jobs) {
        const pillCls = j.status === "succeeded" ? "pill-ok"
          : j.status === "failed" ? "pill-err"
          : ["running", "syncing", "queued"].includes(j.status) ? "pill-warn" : "pill-muted";
        const durStr = formatDuration(j.started_at, j.finished_at, j.status);
        const runningAttr = (j.status === "running" || j.status === "syncing") && j.started_at
          ? ` data-running-start="${escapeHtml(j.started_at)}"`
          : "";
        const tr = document.createElement("tr");
        if (j.job_id === profState.selectedJobId) tr.classList.add("row-selected");
        tr.innerHTML = `
          <td><strong>${escapeHtml(j.name)}</strong><br/><small class="muted">${escapeHtml(j.job_id)}</small></td>
          <td><span class="pill ${pillCls}">${escapeHtml(PROF_STATUS_ZH[j.status] || j.status)}</span>${j.error ? `<br/><small style="color:var(--err)">${escapeHtml(j.error)}</small>` : ""}</td>
          <td><strong${runningAttr}>${escapeHtml(durStr)}</strong></td>
          <td><span class="prof-tag">${escapeHtml(j.exec_mode)}</span></td>
          <td class="actions">
            <button class="btn btn-secondary btn-sm" data-pj="view">日志</button>
            ${(j.status === "failed" || j.status === "cancelled") ? '<button class="btn btn-secondary btn-sm" data-pj="retry">重试</button>' : ""}
            ${["queued", "running", "syncing"].includes(j.status) ? '<button class="btn btn-danger btn-sm" data-pj="cancel">取消</button>' : ""}
            <button class="btn btn-ghost btn-sm" data-pj="del">删除</button>
          </td>
        `;
        tr.querySelector('[data-pj="view"]').addEventListener("click", () => selectProfilerJob(j));
        const cancelBtn = tr.querySelector('[data-pj="cancel"]');
        if (cancelBtn) {
          cancelBtn.addEventListener("click", async () => {
            await api(`/api/profiler/jobs/${encodeURIComponent(j.job_id)}/cancel`, { method: "POST" });
            refreshProfilerJobs({ afterMutation: true });
          });
        }
        const retryBtn = tr.querySelector('[data-pj="retry"]');
        if (retryBtn) {
          retryBtn.addEventListener("click", async () => {
            const res = await api(`/api/profiler/jobs/${encodeURIComponent(j.job_id)}/retry`, { method: "POST" });
            await refreshProfilerJobs({ afterMutation: true });
            if (res.record) selectProfilerJob(res.record);
          });
        }
        tr.querySelector('[data-pj="del"]').addEventListener("click", async () => {
          if (!confirm(`确定删除采集记录 ${j.job_id}？`)) return;
          await api(`/api/profiler/jobs/${encodeURIComponent(j.job_id)}`, { method: "DELETE" });
          if (profState.selectedJobId === j.job_id) {
            profState.selectedJobId = null;
            closeProfilerLogStream();
            $("#prof-log-view").textContent = "请选择左侧采集任务查看实时输出...";
          }
          refreshProfilerJobs({ afterMutation: true });
        });
        tbody.appendChild(tr);
      }
    } catch {}
  }

  async function refreshProfilerTab() {
    if (!profState.initialized) {
      initProfilerListeners();
      profState.initialized = true;
      await Promise.all([refreshProfilerInventory(), refreshSshTargets()]);
    }
  }

  function initProfilerListeners() {
    $("#btn-prof-refresh")?.addEventListener("click", () => refreshProfilerInventory());
    $("#btn-prof-jobs-refresh")?.addEventListener("click", () => updateTaskPolling({ refreshNow: true }));
    $("#prof-filter-hw")?.addEventListener("change", () => renderProfilerMatrix());
    $("#prof-filter-status")?.addEventListener("change", () => renderProfilerMatrix());
    $("#prof-filter-q")?.addEventListener("input", () => renderProfilerMatrix());

    [
      "#prof-cmd", "#prof-model", "#prof-hardware", "#prof-tp",
      "#prof-tp-refresh", "#prof-slice-group", "#prof-hw-npus",
      "#prof-exec-mode", "#prof-gpu-devices", "#prof-docker-image",
      "#prof-ssh-target", "#prof-ssh-port", "#prof-ssh-key", "#prof-ssh-password",
      "#prof-ssh-repo", "#prof-ssh-docker", "#prof-ssh-sudo", "#prof-ssh-rsync",
      "#prof-variant", "#prof-dp", "#prof-ep", "#prof-max-model-len",
      "#prof-max-batched", "#prof-max-seqs", "#prof-gpu-util", "#prof-mtp",
    ].forEach((sel) => {
      const el = $(sel);
      if (!el) return;
      el.addEventListener("change", () => refreshProfilerCommandPreview());
      if (el.tagName === "INPUT" && el.type !== "checkbox") {
        el.addEventListener("input", () => refreshProfilerCommandPreview());
      }
    });

    $("#prof-ssh-saved")?.addEventListener("change", (e) => {
      const idx = parseInt(e.target.value, 10);
      const t = profState.sshTargets[idx];
      if (!t) return;
      $("#prof-ssh-target").value = t.ssh_target || "";
      $("#prof-ssh-port").value = t.ssh_port || 22;
      if ($("#prof-ssh-key")) $("#prof-ssh-key").value = t.ssh_key || "";
      if (t.remote_repo) $("#prof-ssh-repo").value = t.remote_repo;
      $("#prof-ssh-docker").value = t.remote_runtime || (t.remote_docker === false ? "python" : "docker");
      $("#prof-ssh-sudo").checked = t.remote_sudo === true;
      $("#prof-docker-image").value = t.docker_image || "vllm/vllm-openai:v0.35.0";
      $("#prof-gpu-devices").value = t.gpu_devices || "0";
      refreshProfilerCommandPreview();
    });

    $("#btn-prof-ssh-probe")?.addEventListener("click", async () => {
      const statusEl = $("#prof-ssh-probe-status");
      statusEl.textContent = "正在连接并探测远程 GPU...";
      try {
        const res = await api("/api/profiler/ssh-probe", {
          method: "POST",
          body: JSON.stringify({
            ssh_target: $("#prof-ssh-target").value,
            ssh_port: parseInt($("#prof-ssh-port").value, 10) || 22,
            ssh_key: $("#prof-ssh-key")?.value || "",
            ssh_password: $("#prof-ssh-password")?.value || "",
            remote_repo: $("#prof-ssh-repo").value,
          }),
        });
        if (!res.ok) {
          statusEl.style.color = "var(--err)";
          statusEl.textContent = res.error || "连接失败";
        } else {
          statusEl.style.color = "var(--ok)";
          const gpuTxt = res.gpus && res.gpus.length ? `检测到 ${res.gpus.length} 张 GPU（${res.gpus[0]}）` : "未检测到 GPU";
          const repoTxt = res.repo_exists === false ? " · ⚠ 远程目录不存在" : (res.repo_exists === true ? " · 仓库目录存在" : "");
          statusEl.textContent = `连接成功：${gpuTxt}${res.docker_version ? ` · ${res.docker_version}` : ""}${repoTxt}`;
        }
      } catch (err) {
        statusEl.style.color = "var(--err)";
        statusEl.textContent = err.message;
      }
    });

    $("#btn-prof-ssh-save")?.addEventListener("click", async () => {
      const host = ($("#prof-ssh-target").value || "").trim();
      if (!host) {
        alert("请先填写 SSH 目标（例如 user@10.0.0.8）");
        return;
      }
      const label = prompt("请输入该远程 GPU 节点的显示名称：", host);
      if (!label) return;
      const entry = {
        label: label.trim(),
        ssh_target: host,
        ssh_port: parseInt($("#prof-ssh-port").value, 10) || 22,
        ssh_key: ($("#prof-ssh-key")?.value || "").trim(),
        remote_repo: ($("#prof-ssh-repo").value || "").trim(),
        remote_runtime: $("#prof-ssh-docker").value,
        remote_sudo: $("#prof-ssh-sudo").checked,
        docker_image: ($("#prof-docker-image").value || "").trim() || "vllm/vllm-openai:v0.35.0",
        gpu_devices: ($("#prof-gpu-devices").value || "").trim() || "0",
        source: "saved",
      };
      const next = [...profState.sshTargets.filter((x) => x.source !== "ssh_config" && x.ssh_target !== host), entry];
      await api("/api/profiler/ssh-targets", { method: "POST", body: JSON.stringify({ targets: next }) });
      await refreshSshTargets();
      alert("已保存远程 SSH 节点配置（不包含密码/Token）");
    });

    $("#btn-prof-copy-cmd")?.addEventListener("click", async () => {
      const txt = $("#prof-cmd-preview").textContent || "";
      if (!txt) return;
      await navigator.clipboard.writeText(txt);
      alert("采集命令已复制到剪贴板");
    });

    $("#btn-prof-submit")?.addEventListener("click", async () => {
      const spec = collectProfilerSpec();
      try {
        const res = await api("/api/profiler/jobs", { method: "POST", body: JSON.stringify(spec) });
        await refreshProfilerJobs({ afterMutation: true });
        if (res.record) selectProfilerJob(res.record);
      } catch (err) {
        alert(`启动采集失败：${err.message}`);
      }
    });

    $("#btn-prof-import")?.addEventListener("click", () => $("#file-prof-import").click());
    $("#file-prof-import")?.addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      try {
        const buf = await file.arrayBuffer();
        const resp = await fetch(`/api/profiler/import?filename=${encodeURIComponent(file.name)}`, {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: buf,
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.detail || "导入失败");
        alert(`导入成功：共解压 ${data.extracted_count} 个文件（硬件：${(data.top_dirs || []).join(", ")}）`);
        await refreshProfilerInventory();
        const hws = await api("/api/hardware");
        state.catalog.hardware = hws;
        renderCluster();
      } catch (err) {
        alert(`导入性能包失败：${err.message}`);
      } finally {
        e.target.value = "";
      }
    });
  }

  boot().catch((err) => {
    console.error("WebUI boot failed:", err);
    alert(`WebUI 初始化失败：${err.message}`);
  });
})();
