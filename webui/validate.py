"""Configuration validation adapter for WebUI.

Prefers authoritative validation using ``serving.core`` (when running inside the
simulator environment with all dependencies installed), and falls back to
structural + core constraint checks when running on a minimal host Python.
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_VALID_CC_MODES = {1, 3, 7, 8, 10}
_VALID_FAULT_EFFECTS = {"bandwidth", "loss", "delay", "down"}
_VALID_DOWN_MODES = {"hard", "blackhole"}

_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_BACKEND_EXACT_MESSAGES: dict[str, str] = {
    "Logical ns3 dimensions do not cover all NPUs": (
        "ns-3 逻辑维度乘积无法覆盖全部 NPU（所有实例的 tp_size / pp_size / dp_group 必须构成规整的逻辑网格，"
        "请检查各实例并行度与 dp_group 设置，或确认是否存在异构/未配对实例）"
    ),
    "ns3.switches must contain the IDs count..count+len(switches)-1": (
        "ns3.switches 的交换机编号必须从 NPU 总数开始连续递增（total_npus .. total_npus+交换机数-1），"
        "请修正编号或重新生成拓扑"
    ),
    "Explicit ns3 switches require explicit links": (
        "已显式配置 ns3.switches，必须同时配置 ns3.links 链路列表"
    ),
    "ns3 must be an object": "ns3 配置必须是 JSON 对象",
    "ns3.links must be a list": "ns3.links 必须是数组",
    "Invalid ns3 link fields": "ns3.links 中存在非法或缺失的链路字段（请检查 src、dst、rate、latency 等字段）",
    "Invalid ns3 link endpoints": "ns3.links 中存在无效的端点 ID（节点编号越界或出现自环）",
    "Invalid ns3 link rate or error probability": "ns3.links 中的带宽必须为正数，且误码率（error_rate）必须在 [0, 1] 之间",
    "Parallel ns3 links must have identical rate, latency, error rate and link_class": (
        "同一对端点之间的并行链路必须具有相同的带宽、延迟、误码率和 link_class"
    ),
    "ns3.config must contain supported template keys": "ns3.config 中包含不受支持的配置键",
    "ns3.packet_payload_size must be an integer between 64 and 65500": (
        "ns3.packet_payload_size 必须是 64 到 65500 之间的整数"
    ),
    "ns3 output, topology, and fault_injection keys are managed automatically": (
        "ns3.config 中的输出路径、拓扑文件及故障注入相关键由仿真器自动管理，请勿手动覆写"
    ),
    "Use ns3.packet_payload_size to set the packet payload": (
        "请使用 ns3.packet_payload_size 设置报文负载大小，勿在 ns3.config 中设置 PACKET_PAYLOAD_SIZE"
    ),
    "ns3.config.ENABLE_NETWORK_MONITOR must be 0 or 1": "ns3.config.ENABLE_NETWORK_MONITOR 必须为 0 或 1",
    "ns3.config.ENABLE_COMM_TRACE must be 0, 1, or 2": "ns3.config.ENABLE_COMM_TRACE 必须为 0、1 或 2",
    "ns3.config.IB_RETRY_CNT must be an integer from 0 to 7": "ns3.config.IB_RETRY_CNT 必须是 0 到 7 之间的整数",
    "ns3.config.HEADROOM_FACTOR must be a positive integer": "ns3.config.HEADROOM_FACTOR 必须是正整数",
    "ns3.host_dispatch_latency_ns must be a nonnegative int64": "ns3.host_dispatch_latency_ns 必须是非负 64 位整数",
    "ns3.max_subflows must be a nonnegative uint32": "ns3.max_subflows 必须是非负 32 位整数",
    "ns3.min_subflow_bytes must be a positive uint64": "ns3.min_subflow_bytes 必须是正 64 位整数",
    "ns3.pxn_chunk must be a positive uint64": "ns3.pxn_chunk 必须是正 64 位整数",
    "ns3.dump_routes must be a boolean or a non-empty file path": "ns3.dump_routes 必须是布尔值或非空文件路径",
    "ns3.route_policy path must be a non-empty string": "ns3.route_policy 路径必须是非空字符串",
    "ns3.route_policy must be a JSON file path or an object": "ns3.route_policy 必须是 JSON 文件路径或对象",
    "ns3.fault_injection file path must be a non-empty string": "ns3.fault_injection 文件路径必须是非空字符串",
    "ns3.fault_injection must be an object or a JSON file path": "ns3.fault_injection 必须是 JSON 对象或 JSON 文件路径",
    "ns3.fault_injection.rto must be an object": "ns3.fault_injection.rto 必须是 JSON 对象",
    "ns3.fault_injection.faults must be a list": "ns3.fault_injection.faults 必须是数组",
    "Do not specify IB_TIMEOUT / IB_RETRY_CNT in both ns3.fault_injection.rto and ns3.config; use ns3.fault_injection.rto": (
        "请勿同时在 ns3.fault_injection.rto 和 ns3.config 中设置 IB_TIMEOUT / IB_RETRY_CNT，请统一使用 ns3.fault_injection.rto"
    ),
    "ns3.nccl must be a boolean or an object": "ns3.nccl 必须是布尔值或 JSON 对象",
    "ns3.nccl.ops must be a non-empty list of allreduce, allgather, reducescatter": (
        "ns3.nccl.ops 必须是由 allreduce、allgather、reducescatter 组成的非空数组"
    ),
    "ns3.nccl.pxn must be a boolean": "ns3.nccl.pxn 必须是布尔值",
    "ns3.nccl.ll128 must be a boolean or null": "ns3.nccl.ll128 必须是布尔值或 null",
    "ns3.nccl.net_latency_us must be a non-negative number": "ns3.nccl.net_latency_us 必须是非负数值",
    "ns3.nccl.min_ctas cannot exceed max_ctas": "ns3.nccl.min_ctas 不能大于 max_ctas",
    "ns3.nccl.graph must be an object with 'ring' and 'tree'": "ns3.nccl.graph 必须是包含 'ring' 和 'tree' 的对象",
    "hardware defaults.collective_links must be a mapping": "硬件默认配置中的 collective_links 必须是对象映射",
}

_BACKEND_REGEX_RULES: list[tuple[re.Pattern[str], Any]] = [
    (
        re.compile(r"^ns3\.faults\b.*|.*legacy.*ns3\.faults.*", re.IGNORECASE),
        lambda m: "不支持旧版 ns3.faults 字段，请改用新版 ns3.fault_injection 配置",
    ),
    (
        re.compile(r"^ns3\.config\.CC_MODE must be one of (.+)$"),
        lambda m: f"ns3.config.CC_MODE 必须是以下模式之一：{m.group(1)}",
    ),
    (
        re.compile(r"^ns3\.config\.IB_TIMEOUT must be an integer from 0 to 31.*$"),
        lambda m: "ns3.config.IB_TIMEOUT 必须是 0 到 31 之间的整数（0 表示关闭 RTO；1..31 表示 4.096 us × 2^值）",
    ),
    (
        re.compile(r"^ns3\.config\.(\S+) must be a positive integer in ns$"),
        lambda m: f"ns3.config.{m.group(1)} 必须是正整数（单位：ns）",
    ),
    (
        re.compile(r"^Invalid ns3 config value for (\S+)$"),
        lambda m: f"ns3.config.{m.group(1)} 的配置值无效",
    ),
    (
        re.compile(r"^Unknown ns3 settings: (.+)$"),
        lambda m: f"ns3 中存在未知配置项：{m.group(1)}",
    ),
    (
        re.compile(r"^Unknown ns3\.nccl settings: (.+)$"),
        lambda m: f"ns3.nccl 中存在未知配置项：{m.group(1)}",
    ),
    (
        re.compile(r"^ns3\.pxn must be one of (.+)$"),
        lambda m: f"ns3.pxn 必须是 {m.group(1)} 之一",
    ),
    (
        re.compile(r"^ns3 link_class must be one of (.+)$"),
        lambda m: f"ns3 链路的 link_class 必须是 {m.group(1)} 之一",
    ),
    (
        re.compile(r"^ns3 requires uniform (\S+), or explicit ns3\.links$"),
        lambda m: f"ns-3 默认拓扑要求 {m.group(1)} 为统一标量，或请显式配置 ns3.links",
    ),
    (
        re.compile(r"^DP group '([^']+)': (tp_size|ep_size|pp_size) mismatch \((.+?) vs (.+?)\)$"),
        lambda m: f"DP 组 '{m.group(1)}' 内各实例的 {m.group(2)} 不一致（{m.group(3)} 与 {m.group(4)}）",
    ),
    (
        re.compile(r"^DP group '([^']+)': ep_size \((\d+)\) not divisible by dp_group_size \((\d+)\)$"),
        lambda m: f"DP 组 '{m.group(1)}' 的 ep_size ({m.group(2)}) 不能被组内实例数 dp_group_size ({m.group(3)}) 整除",
    ),
    (
        re.compile(r"^DP group '([^']+)': local_ep \((\d+)\) > tp_size \((\d+)\)$"),
        lambda m: f"DP 组 '{m.group(1)}' 的单实例专家并行度 local_ep ({m.group(2)}) 大于 tp_size ({m.group(3)})",
    ),
    (
        re.compile(r"^num_npus \((\d+)\) not divisible by (tp_size|pp_size) \((\d+)\)$"),
        lambda m: f"num_npus ({m.group(1)}) 不能被 {m.group(2)} ({m.group(3)}) 整除",
    ),
    (
        re.compile(r"^num_npus \((\d+)\) != tp_size \((\d+)\) \* pp_size \((\d+)\)$"),
        lambda m: f"num_npus ({m.group(1)}) 与 tp_size ({m.group(2)}) * pp_size ({m.group(3)}) 不相等",
    ),
    (
        re.compile(r"^Parallelism degrees must be >= 1: (.+)$"),
        lambda m: f"并行度必须 >= 1：{m.group(1)}",
    ),
    (
        re.compile(r"^ep_size \((\d+)\) > tp_size \((\d+)\) requires dp_group to be set$"),
        lambda m: f"ep_size ({m.group(1)}) > tp_size ({m.group(2)}) 时必须设置 dp_group",
    ),
    (
        re.compile(r"^pp_size \((\d+)\) exceeds the model's transformer block count \((\d+)\).*$"),
        lambda m: f"pp_size ({m.group(1)}) 超过了模型层数 ({m.group(2)})，流水线阶段不能为空",
    ),
    (
        re.compile(r"^ep_size \((\d+)\) must divide the model's expert count \((\d+)\)$"),
        lambda m: f"ep_size ({m.group(1)}) 必须能整除模型专家数 ({m.group(2)})",
    ),
    (
        re.compile(r"^Number of nodes \((\d+)\) does not match 'num_nodes' \((\d+)\)\.?$"),
        lambda m: f"实际节点数 ({m.group(1)}) 与 num_nodes ({m.group(2)}) 不一致",
    ),
    (
        re.compile(r"^Number of instances \((\d+)\) does not match 'num_instances' \((\d+)\)\.?$"),
        lambda m: f"实际实例数 ({m.group(1)}) 与 num_instances ({m.group(2)}) 不一致",
    ),
    (
        re.compile(r"^Invalid pd_type '([^']*)' in instance (\d+)\..*$"),
        lambda m: f"实例 {m.group(2)} 的 pd_type '{m.group(1)}' 无效，必须为 'prefill'、'decode' 或留空",
    ),
    (
        re.compile(r"^'([^']+)' must have exactly (\d+) value\(s\) to match the ASTRA-Sim topology dimensions, but got (\d+)\.?$"),
        lambda m: f"'{m.group(1)}' 需要恰好 {m.group(2)} 个值以匹配 ASTRA-Sim 拓扑维度，当前提供了 {m.group(3)} 个",
    ),
    (
        re.compile(r"^Invalid location for ([^:]+): '([^']+)'\. Not found in memory configuration.*$"),
        lambda m: f"内存放置位置 {m.group(1)}='{m.group(2)}' 无效，未在内存配置中找到该设备",
    ),
    (
        re.compile(r"^Unknown memory placement name '([^']+)'$"),
        lambda m: f"未知的内存放置位置名称 '{m.group(1)}'",
    ),
    (
        re.compile(r"^Faults '([^']+)' and '([^']+)' overlap on axis '([^']+)' for link direction (.+)$"),
        lambda m: f"故障规则 '{m.group(1)}' 与 '{m.group(2)}' 在有向链路 {m.group(4)}（类型 '{m.group(3)}'）上时间重叠",
    ),
    (
        re.compile(r"^ns3\.fault_injection fault '([^']+)' partitions (same-tier )?NPU endpoints when (\S+) link (.+) goes down$"),
        lambda m: (
            f"故障规则 '{m.group(1)}' 断开 {m.group(3)} 链路 {m.group(4)} 后会导致"
            f"{'同层 ' if m.group(2) else ''}NPU 端点网络分区（完全不通）；若需允许临时断链请将 on_partition 设为 warn"
        ),
    ),
    (
        re.compile(r"^Duplicate fault id '([^']+)' in ns3\.fault_injection\.faults$"),
        lambda m: f"故障规则 ID '{m.group(1)}' 重复",
    ),
    (
        re.compile(r"^ns3\.fault_injection expands to more than max_events=(\d+) events.*$"),
        lambda m: f"故障规则展开后的总事件数超过上限 max_events={m.group(1)}，请增大 period_ns、缩短时间范围或调高 max_events",
    ),
    (
        re.compile(r"^(.+?)\.schedule expands to (\d+) events, exceeding max_events=(\d+)$"),
        lambda m: f"{m.group(1)}.schedule 展开后产生 {m.group(2)} 条事件，超过 max_events={m.group(3)} 上限",
    ),
    (
        re.compile(r"^(.+?)\.target\.direction 'forward' is not supported for down\(mode='hard'\).*$"),
        lambda m: f"{m.group(1)}：down(mode='hard') 不支持单向 forward，请改用 direction='both' 或 mode='blackhole'",
    ),
    (
        re.compile(r"^(.+?) has unknown fields: (.+)$"),
        lambda m: f"{m.group(1)} 包含未知字段：{m.group(2)}",
    ),
    (
        re.compile(r"^(.+?) has fields not valid for (\S+): (.+)$"),
        lambda m: f"{m.group(1)} 包含不适用于 {m.group(2)} 的字段：{m.group(3)}",
    ),
    (
        re.compile(r"^(.+?) (\[[^\]]+\]) is not a configured ns3 link$"),
        lambda m: f"{m.group(1)} 中的链路 {m.group(2)} 不在当前 ns3.links 拓扑中",
    ),
    (
        re.compile(r"^(.+?)\.target contains duplicate link (.+)$"),
        lambda m: f"{m.group(1)}.target 包含重复链路 {m.group(2)}",
    ),
    (
        re.compile(r"^(.+?) must not be a self-loop$"),
        lambda m: f"{m.group(1)} 不能是自环链路",
    ),
    (
        re.compile(r"^(.+?) must be a \[src, dst\] pair of node IDs$"),
        lambda m: f"{m.group(1)} 必须是 [src, dst] 节点 ID 二元组",
    ),
    (
        re.compile(r"^(.+?) must specify exactly one of (.+)$"),
        lambda m: f"{m.group(1)} 必须且只能指定以下字段之一：{m.group(2)}",
    ),
    (
        re.compile(r"^(.+?) and (\S+) are mutually exclusive$"),
        lambda m: f"{m.group(1)} 与 {m.group(2)} 不能同时指定",
    ),
    (
        re.compile(r"^(.+?) must be greater than (\S+)$"),
        lambda m: f"{m.group(1)} 必须大于 {m.group(2)}",
    ),
    (
        re.compile(r"^(.+?)\.id must match .*$"),
        lambda m: f"{m.group(1)}.id 格式无效（仅允许 1~64 位字母、数字、下划线、点或短横线，不能包含空格或逗号）",
    ),
    (
        re.compile(r"^(.+?)\.effect\.error_rate must be a probability in \(0, 1\]$"),
        lambda m: f"{m.group(1)}.effect.error_rate 必须是 (0, 1] 范围内的概率值",
    ),
    (
        re.compile(r"^(.+?)\.effect\.mode must be '([^']+)' or '([^']+)'$"),
        lambda m: f"{m.group(1)}.effect.mode 必须是 '{m.group(2)}' 或 '{m.group(3)}'",
    ),
    (
        re.compile(r"^(.+?)\.effect\.mode must be '([^']+)'$"),
        lambda m: f"{m.group(1)}.effect.mode 必须是 '{m.group(2)}'",
    ),
    (
        re.compile(r"^(.+?)\.schedule\.mode must be 'window' or 'periodic'$"),
        lambda m: f"{m.group(1)}.schedule.mode 必须是 'window' 或 'periodic'",
    ),
    (
        re.compile(r"^(.+?) exceeds int64.*$"),
        lambda m: f"{m.group(1)} 超出 64 位整数上限",
    ),
    (
        re.compile(r"^Invalid JSON in ns3\.fault_injection file '([^']+)': (.+)$"),
        lambda m: f"故障配置文件 '{m.group(1)}' 不是有效的 JSON：{m.group(2)}",
    ),
    (
        re.compile(r"^ns3\.fault_injection file '([^']+)' must contain a JSON object$"),
        lambda m: f"故障配置文件 '{m.group(1)}' 必须包含 JSON 对象",
    ),
    (
        re.compile(r"^ns3\.nccl\.(\S+) must be 'auto' or a non-empty list of (.+)$"),
        lambda m: f"ns3.nccl.{m.group(1)} 必须是 'auto' 或由 {m.group(2)} 组成的非空数组",
    ),
    (
        re.compile(r"^ns3\.nccl\.algo has no valid algorithm for (\S+)$"),
        lambda m: f"ns3.nccl.algo 未给 {m.group(1)} 提供有效算法",
    ),
    (
        re.compile(r"^ns3\.nccl\.(\S+) must be an integer in 1\.\.(\d+)$"),
        lambda m: f"ns3.nccl.{m.group(1)} 必须是 1 到 {m.group(2)} 之间的整数",
    ),
    (
        re.compile(r"^Invalid ns3\.nccl\.graph\.(\S+): (.+)$"),
        lambda m: f"ns3.nccl.graph.{m.group(1)} 无效：{m.group(2)}",
    ),
    (
        re.compile(r"^Unsupported collective link: (.+)$"),
        lambda m: f"不支持的 collective_links 通信操作：{m.group(1)}",
    ),
    (
        re.compile(r"^collective_links\.(\S+) must be a nonempty object$"),
        lambda m: f"collective_links.{m.group(1)} 必须是非空对象",
    ),
    (
        re.compile(r"^Unknown link setting in collective_links\.(\S+)$"),
        lambda m: f"collective_links.{m.group(1)} 包含未知链路字段",
    ),
    (
        re.compile(r"^(.+?) must contain finite positive bandwidths or nonnegative latencies$"),
        lambda m: f"{m.group(1)} 必须包含有限的正带宽或非负延迟",
    ),
    (
        re.compile(r"^(.+?) must be a finite number$"),
        lambda m: f"{m.group(1)} 必须是有限数值",
    ),
    (
        re.compile(r"^(.+?) must be finite$"),
        lambda m: f"{m.group(1)} 必须是有限数值",
    ),
    (
        re.compile(r"^(.+?) must be positive$"),
        lambda m: f"{m.group(1)} 必须为正数",
    ),
    (
        re.compile(r"^(.+?) must be nonnegative$"),
        lambda m: f"{m.group(1)} 必须为非负数",
    ),
    (
        re.compile(r"^(.+?) must be an integer in \[([^,]+), ([^\]]+)\]$"),
        lambda m: f"{m.group(1)} 必须是 [{m.group(2)}, {m.group(3)}] 范围内的整数",
    ),
    (
        re.compile(r"^(.+?) must be a boolean$"),
        lambda m: f"{m.group(1)} 必须是布尔值",
    ),
    (
        re.compile(r"^(.+?) must be an object$"),
        lambda m: f"{m.group(1)} 必须是 JSON 对象",
    ),
    (
        re.compile(r"^(.+?) must be one of (.+)$"),
        lambda m: f"{m.group(1)} 必须是 {m.group(2)} 之一",
    ),
    (
        re.compile(r"^Missing required key '([^']+)' in (.+?)\.?$"),
        lambda m: f"{m.group(2)} 缺少必填字段 '{m.group(1)}'",
    ),
    (
        re.compile(r"^\[Errno 2\] No such file or directory: '([^']+)'$"),
        lambda m: f"找不到文件：{m.group(1)}",
    ),
    (
        re.compile(r"^Memory configuration file '([^']+)' not found\.?$"),
        lambda m: f"找不到内存配置文件：{m.group(1)}",
    ),
]


def _localize_backend_error(msg: str) -> str:
    """Translate English validation exceptions from ``serving.core`` into Chinese."""
    text = msg.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1].strip()
    if not text:
        return "配置校验失败"
    if _HAS_CJK_RE.search(text):
        return text
    if text in _BACKEND_EXACT_MESSAGES:
        return _BACKEND_EXACT_MESSAGES[text]
    for pattern, formatter in _BACKEND_REGEX_RULES:
        match = pattern.match(text)
        if match:
            return formatter(match)
    return f"配置校验失败：{text}"


def _load_model_config(repo_root: Path, model_name: str) -> dict[str, Any] | None:
    candidate = repo_root / "configs" / "model" / f"{model_name}.json"
    if not candidate.is_file():
        return None
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
        return data.get("text_config", data) if isinstance(data, dict) else None
    except Exception:
        return None


def _num_experts(model_cfg: dict[str, Any]) -> int:
    for key in ("num_local_experts", "num_experts", "n_routed_experts"):
        val = model_cfg.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return 0


def _validate_fault_injection(
    fault_cfg: dict[str, Any],
    errors: list[dict[str, str]],
    warnings: list[str],
    *,
    ns3_links: list[dict[str, Any]] | None,
    base_path: str = "/ns3/fault_injection",
) -> None:
    if not isinstance(fault_cfg, dict):
        errors.append({"path": base_path, "msg": "fault_injection 必须是 JSON 对象"})
        return
    enabled = fault_cfg.get("enabled", True)
    if not enabled:
        if isinstance(fault_cfg.get("faults"), list) and len(fault_cfg["faults"]) > 0:
            warnings.append(
                f"已配置 {len(fault_cfg['faults'])} 条故障规则，但全局开关 enabled=false，本次运行不会实际注入故障"
            )
        return

    on_partition = fault_cfg.get("on_partition", "warn")
    if on_partition not in ("warn", "error"):
        errors.append({
            "path": f"{base_path}/on_partition",
            "msg": f"on_partition 必须是 'warn' 或 'error'，当前值为 {on_partition!r}",
        })

    rules = fault_cfg.get("faults", [])
    if not isinstance(rules, list):
        errors.append({"path": f"{base_path}/faults", "msg": "faults 必须是数组"})
        return

    # Build undirected edge set from ns3.links for existence & partition checks
    configured_edges: set[tuple[int, int]] = set()
    if isinstance(ns3_links, list):
        for lk in ns3_links:
            if isinstance(lk, dict) and "src" in lk and "dst" in lk:
                s, d = int(lk["src"]), int(lk["dst"])
                configured_edges.add((min(s, d), max(s, d)))

    # Compute IB RTO total budget in ns: 4096 ns * 2^ib_timeout * ib_retry_cnt
    rto_cfg = fault_cfg.get("rto") if isinstance(fault_cfg.get("rto"), dict) else {}
    rto_enabled = rto_cfg.get("enabled", True)
    ib_timeout = int(rto_cfg.get("ib_timeout", 20))
    ib_retry_cnt = int(rto_cfg.get("ib_retry_cnt", 7))
    rto_budget_ns = (4096 * (1 << ib_timeout) * ib_retry_cnt) if (rto_enabled and ib_retry_cnt > 0) else 0

    # Track (directed_edge, axis) -> list of (start_ns, end_ns, rule_idx) for overlap detection
    intervals: dict[tuple[tuple[int, int], str], list[tuple[int, int, int]]] = {}

    for idx, rule in enumerate(rules):
        rpath = f"{base_path}/faults/{idx}"
        if not isinstance(rule, dict):
            errors.append({"path": rpath, "msg": "故障规则必须是 JSON 对象"})
            continue
        if rule.get("enabled") is False:
            continue

        target = rule.get("target")
        effect = rule.get("effect")
        schedule = rule.get("schedule")
        if not isinstance(target, dict):
            errors.append({"path": f"{rpath}/target", "msg": "缺少 target（目标链路）配置"})
            continue
        if not isinstance(effect, dict):
            errors.append({"path": f"{rpath}/effect", "msg": "缺少 effect（故障效果）配置"})
            continue
        if not isinstance(schedule, dict):
            errors.append({"path": f"{rpath}/schedule", "msg": "缺少 schedule（触发计划）配置"})
            continue

        kind = effect.get("type")
        if kind not in _VALID_FAULT_EFFECTS:
            errors.append({
                "path": f"{rpath}/effect/type",
                "msg": f"effect.type 必须是 {sorted(_VALID_FAULT_EFFECTS)} 之一，当前值为 {kind!r}",
            })
            continue
        direction = target.get("direction", "both")
        if direction not in ("both", "forward"):
            errors.append({
                "path": f"{rpath}/target/direction",
                "msg": f"direction 必须是 'both' 或 'forward'，当前值为 {direction!r}",
            })
        if kind == "down":
            mode = effect.get("mode", "hard")
            if mode not in _VALID_DOWN_MODES:
                errors.append({
                    "path": f"{rpath}/effect/mode",
                    "msg": f"down 故障的 mode 必须是 'hard' 或 'blackhole'，当前值为 {mode!r}",
                })
            elif mode == "hard" and direction == "forward":
                errors.append({
                    "path": f"{rpath}/target/direction",
                    "msg": "down(mode='hard') 不支持单向 forward，请改用 direction='both' 或 mode='blackhole'",
                })
        elif kind == "bandwidth":
            bw = effect.get("bandwidth_gbps")
            sc = effect.get("scale")
            if (bw is None) == (sc is None) or (bw is not None and float(bw) <= 0) or (sc is not None and float(sc) <= 0):
                errors.append({
                    "path": f"{rpath}/effect",
                    "msg": "bandwidth 故障必须指定正数的 bandwidth_gbps（或 scale）",
                })
        elif kind == "loss":
            er = effect.get("error_rate")
            if er is None or not (0 < float(er) <= 1.0):
                errors.append({
                    "path": f"{rpath}/effect/error_rate",
                    "msg": "loss 故障的 error_rate 必须在 (0, 1] 之间",
                })
        elif kind == "delay":
            dn = effect.get("delay_ns")
            sc = effect.get("scale")
            if (dn is None) == (sc is None) or (dn is not None and float(dn) < 0):
                errors.append({
                    "path": f"{rpath}/effect",
                    "msg": "delay 故障必须指定非负的 delay_ns（或 scale）",
                })

        # Resolve directed edges for existence & conflict detection
        edges: list[tuple[int, int]] = []
        raw_pairs: list[list[int]] = []
        if "link" in target and isinstance(target["link"], list) and len(target["link"]) == 2:
            raw_pairs = [target["link"]]
        elif "links" in target and isinstance(target["links"], list):
            raw_pairs = [p for p in target["links"] if isinstance(p, list) and len(p) == 2]
        if not raw_pairs:
            errors.append({"path": f"{rpath}/target", "msg": "必须指定目标链路 target.link [src, dst]"})
            continue
        for pair in raw_pairs:
            s, d = int(pair[0]), int(pair[1])
            if s == d:
                errors.append({"path": f"{rpath}/target/link", "msg": f"目标链路不能是自环 [{s}, {d}]"})
                continue
            if configured_edges and (min(s, d), max(s, d)) not in configured_edges:
                errors.append({
                    "path": f"{rpath}/target/link",
                    "msg": f"目标链路 [{s}, {d}] 不在当前 ns3.links 拓扑中，请重新选择有效链路",
                })
            edges.append((s, d))
            if direction == "both":
                edges.append((d, s))

        # Schedule window check
        smode = schedule.get("mode", "window")
        if smode not in ("window", "periodic"):
            errors.append({
                "path": f"{rpath}/schedule/mode",
                "msg": f"schedule.mode 必须是 'window' 或 'periodic'，当前值为 {smode!r}",
            })
            continue
        if smode == "window":
            start_ns = schedule.get("start_ns", 0)
            end_ns = schedule.get("end_ns")
            if end_ns is None and schedule.get("duration_ns") is not None:
                end_ns = start_ns + schedule["duration_ns"]
            if end_ns is not None and end_ns <= start_ns:
                errors.append({
                    "path": f"{rpath}/schedule",
                    "msg": f"结束时间 ({end_ns} ns) 必须大于开始时间 ({start_ns} ns)",
                })
                continue
            # Pre-flight check: unrecoverable down/blackhole or outage exceeding IB RTO
            if kind == "down":
                if end_ns is None:
                    errors.append({
                        "path": f"{rpath}/schedule",
                        "msg": "断链/黑洞故障未设置结束时间，可能导致仿真超时失败或无限期阻塞",
                    })
                elif rto_budget_ns > 0 and (end_ns - start_ns) > rto_budget_ns:
                    errors.append({
                        "path": f"{rpath}/schedule",
                        "msg": (
                            f"断链持续时间 ({(end_ns - start_ns)/1e6:.2f} ms) 超过 IB RTO 重传总预算 "
                            f"({rto_budget_ns/1e6:.2f} ms)，仿真运行中会触发 'RDMA retry count exceeded' 报错；"
                            "请缩短故障窗口或增大 rto.ib_timeout / rto.ib_retry_cnt"
                        ),
                    })
                elif not rto_enabled:
                    errors.append({
                        "path": f"{base_path}/rto",
                        "msg": "存在断链/黑洞故障但已关闭 RTO，仿真可能因缺少重传机制而发生阻塞",
                    })
            axis = f"down:{effect.get('mode', 'hard')}" if kind == "down" else kind
            eff_end = end_ns if end_ns is not None else 10**18
            for edge in edges:
                key = (edge, axis)
                for prev_s, prev_e, prev_idx in intervals.get(key, []):
                    if start_ns < prev_e and prev_s < eff_end:
                        errors.append({
                            "path": f"{rpath}/schedule",
                            "msg": (
                                f"故障规则 #{idx} 与规则 #{prev_idx} 在有向链路 "
                                f"{edge[0]}->{edge[1]}（类型 '{axis}'）上时间重叠"
                            ),
                        })
                intervals.setdefault(key, []).append((start_ns, eff_end, idx))


def _check_fault_partition(
    fault_cfg: dict[str, Any],
    ns3_links: list[dict[str, Any]] | None,
    total_npus: int,
    errors: list[dict[str, str]],
    warnings: list[str],
    base_path: str = "/ns3/fault_injection",
) -> None:
    """Check whether any down/blackhole/100%-loss fault completely disconnects NPU endpoints."""
    if not isinstance(ns3_links, list) or not ns3_links or total_npus <= 1:
        return
    if not fault_cfg.get("enabled", True):
        return

    on_partition = fault_cfg.get("on_partition", "error")
    allow_fallback = bool(fault_cfg.get("allow_cross_tier_fallback", False))

    # Build initial adjacency (overall and per-tier)
    all_edges: list[tuple[int, int, str]] = []
    for lk in ns3_links:
        if isinstance(lk, dict) and "src" in lk and "dst" in lk:
            s, d = int(lk["src"]), int(lk["dst"])
            cls = str(lk.get("link_class") or "default").lower()
            all_edges.append((min(s, d), max(s, d), cls))

    def _reachable_pairs(edges_subset: list[tuple[int, int, str]]) -> set[tuple[int, int]]:
        adj: dict[int, list[int]] = {}
        for u, v, _ in edges_subset:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
        pairs: set[tuple[int, int]] = set()
        for src in range(total_npus):
            seen = {src}
            stack = [src]
            while stack:
                cur = stack.pop()
                for nb in adj.get(cur, ()):
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            for dst in seen:
                if dst > src and dst < total_npus:
                    pairs.add((src, dst))
        return pairs

    # Collect blocking (disconnecting) intervals per edge
    events: list[tuple[int, int, tuple[int, int], str]] = []
    for idx, rule in enumerate(fault_cfg.get("faults") or []):
        if not isinstance(rule, dict) or rule.get("enabled") is False:
            continue
        eff = rule.get("effect") or {}
        etype = eff.get("type")
        blocks_traffic = (
            etype == "down"
            or (etype == "loss" and float(eff.get("error_rate") or 0) >= 1.0)
        )
        if not blocks_traffic:
            continue
        sched = rule.get("schedule") or {}
        if sched.get("mode", "window") != "window":
            continue
        start_ns = int(sched.get("start_ns", 0))
        end_ns = sched.get("end_ns")
        if end_ns is None and sched.get("duration_ns") is not None:
            end_ns = start_ns + int(sched["duration_ns"])
        tgt = rule.get("target") or {}
        raw_pairs = [tgt["link"]] if isinstance(tgt.get("link"), list) and len(tgt["link"]) == 2 else (tgt.get("links") or [])
        rid = str(rule.get("id") or f"fault_{idx}")
        for p in raw_pairs:
            if isinstance(p, list) and len(p) == 2:
                e = (min(int(p[0]), int(p[1])), max(int(p[0]), int(p[1])))
                events.append((start_ns, 1, e, rid))
                if end_ns is not None:
                    events.append((int(end_ns), 0, e, rid))

    if not events:
        return

    # Baseline reachability (overall or per link_class tier)
    if allow_fallback:
        base_reach = {"all": _reachable_pairs(all_edges)}
    else:
        classes = {c for _, _, c in all_edges}
        base_reach = {
            c: _reachable_pairs([x for x in all_edges if x[2] == c])
            for c in classes
        }

    events.sort(key=lambda x: (x[0], x[1]))
    down_counts: dict[tuple[int, int], int] = {}
    for _, action, edge, rid in events:
        if action == 1:
            down_counts[edge] = down_counts.get(edge, 0) + 1
        else:
            down_counts[edge] = max(0, down_counts.get(edge, 0) - 1)
        if action != 1:
            continue
        remaining = [x for x in all_edges if down_counts.get((x[0], x[1]), 0) == 0]
        partitioned_tier = None
        if allow_fallback:
            if not base_reach["all"].issubset(_reachable_pairs(remaining)):
                partitioned_tier = "全局网络"
        else:
            for c, req in base_reach.items():
                if req and not req.issubset(_reachable_pairs([x for x in remaining if x[2] == c])):
                    partitioned_tier = f"{c} 层"
                    break
        if partitioned_tier is not None:
            msg = (
                f"故障规则 '{rid}' 断开链路 [{edge[0]}, {edge[1]}] 后会导致{partitioned_tier}网络分区（端点完全不通），"
                "仿真将无法完成集合通信；若需测试可恢复的临时断链，请将 on_partition 设为 warn 或改选存在冗余路径的链路"
            )
            if on_partition == "error":
                errors.append({"path": f"{base_path}/faults", "msg": msg})
            else:
                warnings.append(msg)
            break


def _structural_validate(
    spec: dict[str, Any],
    repo_root: Path,
) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    """Pure-Python structural & domain-constraint validation."""
    errors: list[dict[str, str]] = []
    warnings: list[str] = []

    cluster = copy.deepcopy(spec.get("cluster") or {})
    cli = spec.get("cli") or {}
    fault = spec.get("fault") or {}
    workload = spec.get("workload") or {}
    backend = cli.get("network_backend", "ns3")
    if backend == "ns3" and isinstance(cluster, dict):
        cluster.pop("collective_links", None)

    if not isinstance(cluster, dict):
        errors.append({"path": "/cluster", "msg": "集群配置必须是 JSON 对象"})
        return errors, warnings, {}

    nodes = cluster.get("nodes")
    if not isinstance(nodes, list) or len(nodes) == 0:
        errors.append({"path": "/nodes", "msg": "集群至少需要定义 1 个节点（nodes）"})
        return errors, warnings, cluster

    num_nodes = cluster.get("num_nodes")
    if num_nodes is not None and num_nodes != len(nodes):
        errors.append({
            "path": "/num_nodes",
            "msg": f"num_nodes ({num_nodes}) 与实际节点数 ({len(nodes)}) 不一致",
        })

    # Apply hardware defaults if available
    try:
        from serving.core.hardware_defaults import apply_hardware_defaults
        apply_hardware_defaults(cluster, logger=None)
    except Exception:
        pass

    async_sched = cli.get("async_scheduling", True)
    total_npus = 0

    for n_idx, node in enumerate(nodes):
        if not isinstance(node, dict):
            errors.append({"path": f"/nodes/{n_idx}", "msg": "节点配置必须是 JSON 对象"})
            continue
        instances = node.get("instances")
        if not isinstance(instances, list) or len(instances) == 0:
            errors.append({"path": f"/nodes/{n_idx}/instances", "msg": "节点至少需要包含 1 个实例（instances）"})
            continue
        for i_idx, inst in enumerate(instances):
            ipath = f"/nodes/{n_idx}/instances/{i_idx}"
            if not isinstance(inst, dict):
                errors.append({"path": ipath, "msg": "实例配置必须是 JSON 对象"})
                continue
            model_name = inst.get("model_name")
            if not model_name:
                errors.append({"path": f"{ipath}/model_name", "msg": "必须填写 model_name（模型名称）"})
            model_cfg = _load_model_config(repo_root, model_name) if model_name else None
            if model_name and model_cfg is None:
                warnings.append(f"未找到模型配置文件 configs/model/{model_name}.json")

            tp = inst.get("tp_size")
            pp = inst.get("pp_size", 1)
            ep = inst.get("ep_size")
            num_npus = inst.get("num_npus")
            dp_group = inst.get("dp_group")

            if pp is None:
                pp = 1
            if tp is None and num_npus is not None and pp >= 1 and num_npus % pp == 0:
                tp = num_npus // pp
            elif tp is None:
                tp = 1
            if num_npus is None:
                num_npus = tp * pp
            inst["tp_size"] = tp
            inst["pp_size"] = pp
            inst["num_npus"] = num_npus

            if tp < 1:
                errors.append({"path": f"{ipath}/tp_size", "msg": f"tp_size 必须 >= 1，当前值为 {tp}"})
            if pp < 1:
                errors.append({"path": f"{ipath}/pp_size", "msg": f"pp_size 必须 >= 1，当前值为 {pp}"})
            if num_npus != tp * pp:
                errors.append({
                    "path": f"{ipath}/num_npus",
                    "msg": f"num_npus ({num_npus}) 与 tp_size ({tp}) * pp_size ({pp}) 不相等",
                })
            if ep is not None:
                if ep < 1:
                    errors.append({"path": f"{ipath}/ep_size", "msg": f"ep_size 必须 >= 1，当前值为 {ep}"})
                if dp_group is None and ep > tp:
                    errors.append({
                        "path": f"{ipath}/ep_size",
                        "msg": f"ep_size ({ep}) > tp_size ({tp}) 时必须设置 dp_group",
                    })
            if model_cfg:
                n_layers = model_cfg.get("num_hidden_layers")
                if n_layers is not None and pp > n_layers:
                    errors.append({
                        "path": f"{ipath}/pp_size",
                        "msg": f"pp_size ({pp}) 超过了模型层数 num_hidden_layers ({n_layers})",
                    })
                n_exp = _num_experts(model_cfg)
                if n_exp > 0 and ep is not None and ep > 0 and n_exp % ep != 0:
                    errors.append({
                        "path": f"{ipath}/ep_size",
                        "msg": f"模型专家数 num_experts ({n_exp}) 不能被 ep_size ({ep}) 整除",
                    })
            total_npus += num_npus

    # ns-3 validation
    ns3_block = cluster.get("ns3")
    if backend == "ns3" and isinstance(ns3_block, dict):
        ns3_cfg = ns3_block.get("config") or {}
        if isinstance(ns3_cfg, dict) and "CC_MODE" in ns3_cfg:
            cc_mode = ns3_cfg["CC_MODE"]
            if cc_mode not in _VALID_CC_MODES:
                errors.append({
                    "path": "/ns3/config/CC_MODE",
                    "msg": f"CC_MODE 必须是 {sorted(_VALID_CC_MODES)} 之一，当前值为 {cc_mode!r}",
                })
        host_delay = ns3_block.get("host_dispatch_latency_ns", 0)
        if host_delay and host_delay > 0 and async_sched:
            warnings.append(
                f"已设置 ns3.host_dispatch_latency_ns ({host_delay} ns)，同时启用了异步调度（async_scheduling）；"
                "若不希望两者叠加，请关闭 --async-scheduling"
            )
        if ns3_block.get("links") is None and cluster.get("link_bw") is None:
            warnings.append(
                "ns-3 默认全连接拓扑将继承 hardware.yaml 中的 link_bw；"
                "建议显式设置 link_bw 或配置 ns3.links 以获得精确的包级仿真结果"
            )

    if cluster.get("collective_links") and backend != "analytical":
        errors.append({
            "path": "/collective_links",
            "msg": "collective_links 仅支持在 analytical 网络后端下使用",
        })

    # Fault injection validation
    effective_fault = None
    if fault.get("mode") == "file" and fault.get("config"):
        effective_fault = fault["config"]
    elif fault.get("mode") == "inline" and fault.get("config"):
        effective_fault = fault["config"]
    elif isinstance(ns3_block, dict) and isinstance(ns3_block.get("fault_injection"), dict):
        effective_fault = ns3_block["fault_injection"]

    if effective_fault is not None:
        if backend != "ns3" and effective_fault.get("enabled", True):
            warnings.append("已配置故障注入（ns3.fault_injection），但 analytical 网络后端会忽略该配置")
        ns3_links = ns3_block.get("links") if isinstance(ns3_block, dict) else None
        _validate_fault_injection(effective_fault, errors, warnings, ns3_links=ns3_links)
        if backend == "ns3":
            _check_fault_partition(effective_fault, ns3_links, total_npus, errors, warnings)

        # Mutual exclusion between fault_injection.rto and ns3.config.IB_*
        if (
            effective_fault.get("enabled", True)
            and effective_fault.get("rto")
            and isinstance(ns3_block, dict)
            and isinstance(ns3_block.get("config"), dict)
        ):
            for ib_key in ("IB_TIMEOUT", "IB_RETRY_CNT"):
                if ib_key in ns3_block["config"]:
                    errors.append({
                        "path": f"/ns3/config/{ib_key}",
                        "msg": f"{ib_key} 不能与 ns3.fault_injection.rto 同时配置",
                    })

    # Workload check
    dataset = workload.get("dataset") or cli.get("dataset")
    if dataset:
        ds_path = (repo_root / dataset).resolve()
        try:
            ds_path.relative_to(repo_root.resolve())
        except ValueError:
            errors.append({"path": "/workload/dataset", "msg": "数据集路径必须位于仓库目录内"})
        else:
            if not ds_path.is_file():
                errors.append({"path": "/workload/dataset", "msg": f"找不到数据集文件：{dataset}"})

    return errors, warnings, cluster


def expand_pd_ns3_topology(cluster: dict[str, Any]) -> dict[str, Any]:
    """Transparently expand physical-ID ns3 topology for PD-disaggregated clusters.

    In ASTRA-Sim, each ``pd_type == 'prefill'`` instance reserves ``num_npus * 2``
    logical host IDs (primary + paired shadow rank). Users configure physical GPU
    IDs ``0..P-1`` and switches ``P..P+S-1`` in WebUI; when ``ns3.switches`` uses
    physical numbering, this helper shifts switch IDs and attaches the hidden
    shadow ranks to the same switches as their primary prefill GPUs.
    """
    ns3 = cluster.get("ns3")
    if not isinstance(ns3, dict):
        return cluster
    switches = ns3.get("switches")
    links = ns3.get("links")
    if not isinstance(switches, list) or not switches or not isinstance(links, list):
        return cluster

    phys_to_logical: dict[int, int] = {}
    shadow_for_phys: dict[int, int] = {}
    phys_cursor = 0
    log_cursor = 0
    has_prefill = False

    for node in cluster.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        for inst in node.get("instances") or []:
            if not isinstance(inst, dict):
                continue
            tp = int(inst.get("tp_size") or 1)
            pp = int(inst.get("pp_size") or 1)
            n = int(inst.get("num_npus") or (tp * pp))
            if inst.get("pd_type") == "prefill":
                has_prefill = True
                for k in range(n):
                    phys_to_logical[phys_cursor + k] = log_cursor + k
                    shadow_for_phys[phys_cursor + k] = log_cursor + n + k
                phys_cursor += n
                log_cursor += n * 2
            else:
                for k in range(n):
                    phys_to_logical[phys_cursor + k] = log_cursor + k
                phys_cursor += n
                log_cursor += n

    delta = log_cursor - phys_cursor
    if not has_prefill or delta <= 0:
        return cluster

    sw_ints = [int(s) for s in switches]
    if min(sw_ints) != phys_cursor:
        # Already uses logical IDs; leave untouched.
        return cluster

    def _remap(node_id: int) -> int:
        if node_id in phys_to_logical:
            return phys_to_logical[node_id]
        return node_id + delta

    new_switches = [s + delta for s in sw_ints]
    new_links: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()

    def _add_link(src: int, dst: int, template: dict[str, Any]) -> None:
        key = (min(src, dst), max(src, dst))
        if src == dst or key in seen:
            return
        seen.add(key)
        lk = dict(template)
        lk["src"] = src
        lk["dst"] = dst
        new_links.append(lk)

    for lk in links:
        if not isinstance(lk, dict) or "src" not in lk or "dst" not in lk:
            continue
        s_raw, d_raw = int(lk["src"]), int(lk["dst"])
        s_new, d_new = _remap(s_raw), _remap(d_raw)
        _add_link(s_new, d_new, lk)
        if s_raw in shadow_for_phys:
            _add_link(shadow_for_phys[s_raw], d_new, lk)
        if d_raw in shadow_for_phys:
            _add_link(s_new, shadow_for_phys[d_raw], lk)

    out = copy.deepcopy(cluster)
    out["ns3"]["switches"] = new_switches
    out["ns3"]["links"] = new_links

    # Remap inline fault target links if present
    fi = out["ns3"].get("fault_injection")
    if isinstance(fi, dict) and isinstance(fi.get("faults"), list):
        for rule in fi["faults"]:
            tgt = rule.get("target") if isinstance(rule, dict) else None
            if not isinstance(tgt, dict):
                continue
            if isinstance(tgt.get("link"), list) and len(tgt["link"]) == 2:
                tgt["link"] = [_remap(int(tgt["link"][0])), _remap(int(tgt["link"][1]))]
            if isinstance(tgt.get("links"), list):
                tgt["links"] = [
                    [_remap(int(p[0])), _remap(int(p[1]))]
                    for p in tgt["links"]
                    if isinstance(p, list) and len(p) == 2
                ]
    return out


def validate_spec(spec: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Validate a RunSpec and return ``{ok, errors, warnings, resolved, mode}``."""
    repo_root = Path(repo_root).resolve()
    errors, warnings, resolved = _structural_validate(spec, repo_root)
    mode = "structural"

    # When running inside the simulator environment (rich + yaml + pandas available),
    # also run the authoritative serving.core validators without launching ASTRA-Sim.
    if not errors:
        try:
            from serving.core.config_builder import build_cluster_config
            from serving.core.ns3_config import prepare_ns3_inputs
            from serving.core.run_paths import build_run_paths

            mode = "authoritative"
            cluster_copy = copy.deepcopy(spec.get("cluster") or {})
            fault = spec.get("fault") or {}
            if fault.get("mode") in ("inline", "file") and fault.get("config"):
                cluster_copy.setdefault("ns3", {})["fault_injection"] = fault["config"]

            cli = spec.get("cli") or {}
            backend = cli.get("network_backend", "ns3")
            if backend == "ns3":
                cluster_copy.pop("collective_links", None)
                cluster_copy = expand_pd_ns3_topology(cluster_copy)
            astra_sim = str(repo_root / "astra-sim")

            with tempfile.TemporaryDirectory(prefix="webui_validate_") as tmpdir:
                cfg_file = Path(tmpdir) / "cluster.json"
                cfg_file.write_text(json.dumps(cluster_copy, indent=2), encoding="utf-8")
                inputs_root = os.path.join(tmpdir, "inputs")
                run_paths = build_run_paths(astra_sim, "validate", inputs_root=inputs_root)
                prev_cwd = os.getcwd()
                try:
                    os.chdir(astra_sim)
                    built = build_cluster_config(
                        astra_sim,
                        str(cfg_file),
                        bool(cli.get("enable_local_offloading", False)),
                        bool(cli.get("enable_attn_offloading", False)),
                        inputs_root=run_paths.inputs_root,
                        network_backend=backend,
                        ca_topology=cli.get("ca_topology", "Switch"),
                        analytical_topology=cli.get("analytical_topology", "FullyConnected"),
                    )
                    if backend == "ns3":
                        prepare_ns3_inputs(
                            astra_sim,
                            run_paths,
                            built,
                            cluster_copy.get("ns3"),
                            base_dirs=(tmpdir, str(repo_root)),
                        )
                finally:
                    os.chdir(prev_cwd)
        except ModuleNotFoundError:
            warnings.append(
                "当前未在仿真器完整环境中运行：基础结构校验已通过，但完整的 ASTRA-Sim/ns-3 校验需要仿真器依赖环境"
            )
        except Exception as exc:
            err_path = getattr(exc, "path", "/cluster")
            errors.append({"path": str(err_path), "msg": _localize_backend_error(str(exc))})

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "resolved": resolved,
        "mode": mode,
    }
