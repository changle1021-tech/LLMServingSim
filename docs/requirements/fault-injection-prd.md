# 运行时链路故障注入功能需求文档（PRD）

## 1. 文档概述

| 项目 | 内容 |
| --- | --- |
| **所属系统** | LLMServingSim 2.0（`serving/` + ASTRA-Sim `ns-3` 包级网络后端） |
| **功能名称** | 运行时链路故障注入（Runtime Link Fault Injection, `ns3.fault_injection`） |
| **适用后端** | `--network-backend ns3` |
| **核心模块** | `serving/__main__.py`、`serving/core/ns3_faults.py`、`serving/core/ns3_config.py`、`ns-3/scratch/fault_injector.h`、`ns-3/scratch/common.h`、`qbb-channel.{h,cc}`、`qbb-net-device.{h,cc}`、`rdma-hw.{h,cc}`、`rdma-queue-pair.{h,cc}` |

---

## 2. 背景与目标

### 2.1 业务背景与典型应用场景

大规模 LLM 分布式推理普遍采用 TP、PP、DP、EP 等混合并行策略及多层异构互联网络（机内 NVLink、超节点 Supernode、跨机 RoCE/RDMA）。由于集合通信（AllReduce、AllGather、ReduceScatter、AllToAll）位于每次模型前向迭代的关键路径上，物理链路一旦出现带宽降级、随机丢包、延迟/抖动、单向劣化、静默黑洞、断链或周期闪断，就会直接引发服务尾延迟（TTFT / TPOT P99）飙升、请求积压甚至任务中断。

现实中生产 GPU 集群造价高昂，几乎无法直接在现网拔光纤、制造丢包或模拟灰故障。运行时链路故障注入通过在纯 CPU 的 ns-3 包级仿真环境中按需注入可控故障，主要落地于以下场景：

1. **网络架构与冗余评估**：在集群规划阶段，对比不同网络拓扑（如单上联与双上联、不同交换机冗余配置）在链路中断、降速或闪断时的请求延迟变化，评估网络冗余投入的实际收益。
2. **RDMA / NCCL 网络参数调优**：在离线环境中对比不同的超时重传设置（如调整默认的 `IB_TIMEOUT=20` 约 4.3 秒以匹配在线推理 SLA）及拥塞控制算法（DCQCN / HPCC / TIMELY / DCTCP / HPCC-PINT）与 ECN 阈值，在微丢包和延迟抖动场景下选出更稳健的参数组合。
3. **线上“灰故障”复现与告警阈值制定**：在仿真中重现端口状态仍为 UP、但实际已发生单向丢包、降速、间歇闪断或静默黑洞等异常的场景，结合带宽与延迟曲线辅助定位故障原因，并确定性能跌破 SLA 的临界点，为运维告警和自动切流提供阈值参考。
4. **并行部署方案的容错能力对比**：针对同一模型与负载（尤其是跨机通信密集的 MoE 架构），对比不同 TP/PP/DP/EP 切分方式及路由策略（ECMP、Multi-Subflow、PXN、Route Policy）在跨机网络异常下的影响范围与延迟波动，辅助选择更稳健的部署方案。
5. **故障模拟与演练预验证**：在正式开展线上故障演练前，先在仿真环境中低风险模拟链路瞬断恢复、持续断链超时退出等异常流程，提前验证系统的容错边界与故障恢复表现。
6. **故障自动诊断的前置数据与验证支撑**：作为后续故障自动诊断模块的前置能力，通过可控故障注入批量生成带有精确真值标签（`faults.csv`）的网络监控与推理延迟数据，用于提炼各类故障的观测特征、构建诊断样本集，并客观评测根因定位算法的识别准确率与定位精度。

### 2.2 核心目标

- **配置简单灵活**：把所有故障参数统一放到 `ns3.fault_injection` 里，每条故障只填“改哪条线（`target`）、出什么问题（`effect`）、什么时候发生（`schedule`）”三件事，就能组合出降速、丢包、延迟/抖动、断链、静默黑洞、单向故障和周期闪断；同时提供总开关和单条开关，不用删改配置就能做对照实验。
- **贴近真实网络反应**：故障生效时不是简单叠加固定耗时，而是在 ns-3 物理链路、交换机和 RDMA 协议栈里真实触发对应行为——例如降速后交换机和网卡同步调速、丢包后触发 RDMA 超时重传、抖动时保持同光纤不乱序、断链后自动绕行备用路径。
- **不干扰正常仿真、结果可复现**：不开启故障注入时，仿真速度和结果与原来完全一致，没有任何额外开销；开启后只要配置和随机种子相同，重复运行得到的结果完全一致，方便排查与复现。
- **过程有记录、方便对照分析**：所有实际发生和恢复的故障都会按时间写入 `faults.csv`，配置摘要记入 `network_manifest.json`；可以直接拿来和端口带宽（`port_bandwidth.csv`）、QP 速率（`qp_rate.csv`）、流完成时间（`fct.txt`）以及请求延迟（TTFT / TPOT）对齐，快速定位延迟飙升的根因。

### 2.3 功能边界（Out of Scope）

- **仅作用于 `ns3` 网络后端**：`analytical` 等非包级后端不执行物理链路故障仿真；当集群配置包含启用的 `ns3.fault_injection` 但在非 `ns3` 后端运行时，系统输出告警并跳过故障注入，允许 A/B 对比实验复用同一份集群配置。
- **不做特定硬件实测标定**：故障效果反映 ns-3 包级网络与 RDMA 协议栈模型行为，不承诺与特定厂商网卡/交换机固件的实际故障收敛时长完全一致。
- **聚焦物理链路层**：不涵盖交换机整机宕机、NPU 算力降频（Straggler）及推理实例摘除重调度。
- **看板 UI 绘制独立交付**：本文档固化下游可视化与分析工具依赖的 `faults.csv` 与 `network_manifest.json` 数据契约，看板前端渲染由可视化模块独立承接。

---

## 3. 系统架构与模块职责

### 3.1 端到端架构与数据流

系统遵循**“前端负责语义校验、静态展开与配置编排，后端负责按时序执行绝对值事件与审计落盘”**的分层架构：

```mermaid
flowchart LR
    A["Cluster Config JSON<br/>(ns3.fault_injection)"] --> B["前端故障编译器<br/>(serving/core/ns3_faults.py)"]
    B --> C["ns-3 配置编排层<br/>(serving/core/ns3_config.py)"]
    C --> D1["ns3/faults.txt<br/>(9列固定协议绝对事件表)"]
    C --> D2["ns3/config.txt<br/>(RTO / ECN Map / Seed / Pump)"]
    C --> D3["ns3/network_manifest.json<br/>(结构化故障元数据)"]
    D1 --> E["ns-3 LinkFaultInjector<br/>(scratch/fault_injector.h)"]
    D2 --> E
    E --> F["滚动事件泵 Pump()<br/>+ 五轴有向状态执行"]
    F --> G1["QbbChannel / QbbNetDevice<br/>(Rate / Loss / Delay+Jitter / Blackhole)"]
    F --> G2["Switch MMU & Routing<br/>(ECN / Headroom / Route / RedistributeQp)"]
    F --> G3["RdmaHw IB RTO<br/>(本地 ACK 超时与 Go-Back-N 重传)"]
    F --> H1["ns3/output/faults.csv<br/>(9列结构化审计日志)"]
    G1 --> H2["port_bandwidth.csv / qp_rate.csv / fct.txt"]
    G3 --> H3["Serving 请求级结果 CSV"]
```

### 3.2 核心模块职责

| 层级 | 模块路径 | 职责说明 |
| --- | --- | --- |
| **入口协调** | `serving/__main__.py` | 检查运行后端类型；当非 `ns3` 后端遇到已启用的 `ns3.fault_injection` 时输出 `WARNING` 并跳过故障配置。 |
| **前端故障编译器** | `serving/core/ns3_faults.py` | 校验 `ns3.fault_injection` 全量 Schema；展开 `target`（单/多链路与方向）和 `schedule`（单次/永久/周期闪断）；执行五轴 × 有向边重叠检测与 NPU 连通性/分区检查；生成按时间排序的 9 列绝对值事件文件 `ns3/faults.txt` 与 manifest 摘要。 |
| **前端配置编排** | `serving/core/ns3_config.py` | 调用 `ns3_faults` 编译故障事件；自动补全所有涉及的链路带宽档位至 `KMIN_MAP`/`KMAX_MAP`/`PMAX_MAP`；写入 `FAULT_*` 与 `IB_*` 运行参数至 `ns3/config.txt`；输出 `network_manifest.json`。 |
| **后端故障注入器** | `ns-3/scratch/fault_injector.h` | 封装 `LinkFaultInjector` 类：解析 9 列 `FAULT_FILE`、以 `FAULT_PUMP_WINDOW_NS` 步长滚动投递到期事件、基于 `FAULT_SEED` 派生确定性随机流、驱动链路与路由状态变更、实时记录 9 列 `FAULT_LOG_FILE`（`faults.csv`），并在仿真结束时清理挂起事件与文件句柄。 |
| **物理通道与设备层** | `qbb-channel.{h,cc}`、`qbb-net-device.{h,cc}` | 提供单向线缆延迟与均匀抖动注入（`SetWireDelay` + 线缆 FIFO 保序）、独立按方向随机丢包模型（`RateErrorModel`）、物理端口拉断/恢复（`TakeDown` / `BringUp`）以及与 `loss` 正交解耦的静默黑洞开关（`SetBlackhole`）。 |
| **RDMA 传输层** | `rdma-hw.{h,cc}`、`rdma-queue-pair.{h,cc}` | 提供基于 `IbTimeout` / `IbRetryCnt` 的本地 ACK 超时检测、重复包重发 ACK、Go-Back-N 回退重传、主机 NIC QP 速率重置（`SetNicLinkRate`）、重试耗尽致命终止以及 QP 完成时的 `Simulator::Remove` 定时器清理。 |

---

## 4. 功能需求详述

### 4.1 全局配置与运行控制（`ns3.fault_injection`）

- **FR-01（全局启用开关 `enabled`）**：
  - `enabled` 为布尔值，默认 `true`。
  - 当 `ns3.fault_injection` 未配置、`enabled` 为 `false`，或 `faults` 列表中无已启用规则时，系统按**无故障模式**运行：不生成 `faults.txt` 和 `faults.csv`，不启动事件泵，不开启默认 RTO，仿真行为与纯净运行完全一致。
- **FR-02（非 ns-3 后端兼容策略）**：
  - 当 `--network-backend != ns3` 时：若 `ns3.fault_injection.enabled` 为 `true` 且存在有效规则，输出 `WARNING` 提示故障配置被忽略并继续运行；若 `enabled` 为 `false` 则静默跳过。
- **FR-03（确定性全局随机种子 `seed`）**：
  - `seed` 为非负 64 位整数（默认 `0`），透传为后端 `FAULT_SEED`。
  - 后端所有丢包 `RateErrorModel` 与延迟抖动 `UniformRandomVariable` 的 stream ID 均由 `(FAULT_SEED, link_index, direction, port_index)` 确定性派生，保证同配置同种子完全可复现，切换种子可进行多组随机采样实验。
- **FR-04（拓扑分区策略 `on_partition`）**：
  - 前端按时间顺序模拟所有物理断链（`down` + `mode="hard"`）及其恢复事件，并检查 NPU 端点可达性（仅允许交换机作为中转节点，NPU 端点不转发流量）。
  - `on_partition` 支持两种策略：
    - `"warn"`（默认）：检测到任意时刻出现 NPU 分区时，输出包含断链端点及对应 `link_class` 的 `WARNING` 日志并放行，支持仿真瞬时分区自愈或验证 IB RTO 重试耗尽场景；
    - `"error"`：检测到任意时刻出现 NPU 分区即在前端阻断启动，用于强校验冗余路径拓扑。
- **FR-05（RDMA 本地 ACK 超时策略 `rto`）**：
  - 在 `ns3.fault_injection.rto` 对象中统一声明故障场景下的 RDMA 超时重传行为：
    - `enabled`（`bool`）：存在有效故障事件时默认 `true`；无有效故障事件时不起效；
    - `ib_timeout`（`int`，范围 `1..31`，默认 `20`）：本地 ACK 超时指数，超时时长为 $4.096\ \mu\text{s} \times 2^{\text{ib\_timeout}}$（默认值 `20` 约为 `4.295 s`，对齐 NCCL 2.23+ 默认值；例如 `14` 约为 `67.1 ms`）；
    - `ib_retry_cnt`（`int`，范围 `0..7`，默认 `7`）：无确认进展时的最大重传次数（对齐 NCCL 默认值）。
  - 单一真源校验：禁止同时在 `ns3.fault_injection.rto` 与 `ns3.config` 中配置 `IB_TIMEOUT` 或 `IB_RETRY_CNT`，冲突时前端直接报错。
- **FR-06（事件泵窗口与安全上限）**：
  - `pump_window_ns`（可选正整数，默认 `1_000_000` 即 `1 ms`，范围 `[1_000, 100_000_000]`）：控制后端 `LinkFaultInjector::Pump()` 的滚动预投递窗口大小。
  - `max_events`（可选正整数，默认 `100_000`，范围 `[1, 10_000_000]`）：限制所有规则展开后的总事件条数上限，防止误配极短周期导致内存或事件队列溢出。

---

### 4.2 故障规则模型（`faults[]`）

每条故障规则由 `id`、`enabled`、`target`、`effect`、`schedule` 五个顶层字段组成。

#### 4.2.1 标识与单条开关
- **FR-07**：
  - `id`（可选 `string`，满足 `^[A-Za-z0-9_.-]{1,64}$`，不可含空白字符与逗号）：规则唯一标识，用于报错定位、`network_manifest.json` 及 `faults.csv` 记录；省略时按规则下标自动生成 `fault_0`、`fault_1` 等；列表内不可重复。
  - `enabled`（可选 `bool`，默认 `true`）：设为 `false` 时跳过该规则的展开与注入（仍校验基础 Schema 合法性），方便进行单条故障消融实验。

#### 4.2.2 作用目标（`target`）
- **FR-08（物理链路与方向）**：
  - 链路选择支持互斥二选一：
    - `link: [src, dst]`：单条物理链路；
    - `links: [[src, dst], ...]`：非空多链路列表，前端静态展开为对列表中每条链路分别生效。
  - 节点 ID 合法性：每组 `[src, dst]` 必须为长度 2 的整数列表，满足 `src != dst`，且对应无向边 `{src, dst}` 存在于已配置的 `ns3.links`（或默认全互联拓扑）中；`links` 列表中不允许对同一目标方向重复指定相同边。
  - `direction`（可选，默认 `"both"`）：
    - `"both"`：双向同时作用于 `src -> dst` 与 `dst -> src`；
    - `"forward"`：单向仅作用于 `src -> dst`，严格保留 `[src, dst]` 的顺序，反向链路不受影响。
  - 分层拓扑与并行链路语义：支持作用于任意 `link_class`（`nvlink`、`supernode`、`rdma`、`interconnect`）链路；若 `(src, dst)` 间存在多条并行物理链路，默认作用于该方向上的全部并行端口。

#### 4.2.3 故障效应（`effect`）

故障效应按链路物理属性划分为 4 类，命名与 `ns3.links` 属性一致：

| `effect.type` | 参数约束 | 允许方向 | 注入行为（`action=inject`） | 恢复行为（`action=recover`） |
| --- | --- | --- | --- | --- |
| **`bandwidth`** | `bandwidth_gbps`（正数，decimal Gbit/s）**或** `scale`（正数）二选一互斥；目标速率按 `max(1, round(bps))` 取整 | `both` / `forward` | 调整目标方向发送端 `QbbNetDevice` 线速与 `nbr2if[src][dst].bw`；若发送端为交换机，重配该端口 ECN（`Kmin`/`Kmax`/`Pmax`）、PFC Headroom 与 `pfc_a_shift`；若发送端为主机，调用 `SetNicLinkRate()` 重设该 NIC 上活跃 QP 的最大速率与拥塞控制当前速率。前端自动将目标速率并入 `KMIN_MAP`/`KMAX_MAP`/`PMAX_MAP`。 | 恢复该方向拓扑初始带宽（bit/s），同步刷新交换机 MMU 与主机 QP 线速。 |
| **`loss`** | `error_rate` ∈ `(0, 1]` | `both` / `forward` | 更新目标方向接收端独立 `RateErrorModel` 的按包丢弃概率，作用于该方向所有包（含数据帧、ACK、NACK 及 PFC 帧）。 | 恢复该方向拓扑初始 `error_rate`（默认 `0.0`）。 |
| **`delay`** | `delay_ns`（整数 `≥ 0`）**或** `scale`（正数）二选一互斥；可选 `jitter_ns`（整数 `≥ 0`，默认 `0`） | `both` / `forward` | 调用 `QbbChannel::SetWireDelay()` 在目标方向线缆上对每个包按均匀分布 $[\max(0,\ d - j),\ d + j]$ 采样传播延迟，并强制执行线缆 FIFO 保序（`arrival = max(arrival, m_lastDeliveryTime)`）防止同光纤抖动触发虚假乱序 NACK；同步更新 `nbr2if[src][dst].delay`。 | 恢复该方向拓扑初始 `latency_ns` 并将 `jitter_ns` 归零。 |
| **`down`** | `mode`：`"hard"`（默认）\| `"blackhole"` | `hard` 仅 `both`；`blackhole` 支持 `both` / `forward` | - **`hard`**：双向标记链路不可用并拉断端口（`TakeDown`），清空全网交换机与主机路由表，重算 `CalculateRoutes()` 与 `SetRoutingEntries()`，触发主机侧 `RedistributeQp()` 将流量切换至冗余路径。<br/>- **`blackhole`**：不修改路由表、不触发重路由，在目标方向 `QbbNetDevice` 上开启独立静默黑洞标志（`SetBlackhole(true)`），100% 丢弃经过的所有数据包，精准模拟单向断纤或静默丢包黑洞。 | - **`hard`**：执行 `BringUpLink()` 拉起端口、重算路由并重新分配 QP；此前仍处于活跃窗口的 `bandwidth`/`loss`/`delay` 状态保持不变。<br/>- **`blackhole`**：关闭黑洞标志（`SetBlackhole(false)`），即时恢复转发，不影响同期活跃的 `loss` 概率。 |

**物理建模边界约定**：

1. 带宽变更时，`ReconfigSwitchPort()` 计算 PFC Headroom 始终使用链路拓扑初始标称延迟，不因同期动态延迟故障而自动扩大交换机静态 headroom；
2. 传播延迟故障（`delay`）同样不自动扩大交换机静态 PFC Headroom 与全网基准流控窗口，以真实反映突发延迟对既有无损缓存预算的冲击；
3. 若用户通过 `ns3.config` 手动覆盖 `KMIN_MAP`/`KMAX_MAP`/`PMAX_MAP`，须自行包含所有 `bandwidth` 故障目标速率，否则后端端口重配时报错退出。

#### 4.2.4 时间调度（`schedule`）

时间单位统一为仿真纳秒（uint64 / int64 非负整数，与仿真输出 `Total clocks (ns)` 同源）：

- **FR-09（单次窗口模式 `mode: "window"`，默认）**：
  - `start_ns`：必填，非负整数（`0 <= start_ns <= 2^63 - 1`）。
  - `end_ns` 与 `duration_ns`：可选且**二选一互斥**：
    - `end_ns`：须满足 `start_ns < end_ns <= 2^63 - 1`；
    - `duration_ns`：须满足 `duration_ns >= 1` 且 `start_ns + duration_ns <= 2^63 - 1`，等价于 `end_ns = start_ns + duration_ns`；
    - 二者均省略：表示**永久故障**（仅生成 `inject` 事件，不生成 `recover` 事件）。
- **FR-10（周期闪断模式 `mode: "periodic"`）**：
  - `start_ns`：必填，首次注入时间戳（非负整数）。
  - `on_duration_ns`：必填，每次故障持续时长（正整数）。
  - `period_ns`：必填，周期长度（正整数，必须满足 `period_ns > on_duration_ns`）。
  - `count` 与 `until_ns`：**必填且二选一互斥**：
    - `count`（正整数 `≥ 1`）：生成 `k = 0 .. count - 1` 共 `count` 个窗口 `[start_ns + k * period_ns, start_ns + k * period_ns + on_duration_ns)`；
    - `until_ns`（整数 `> start_ns`）：生成所有满足 `w_start < until_ns` 的窗口，末次窗口结束时间截断为 `min(w_start + on_duration_ns, until_ns)`。
  - 所有周期窗口均由前端静态展开，总展开事件数受 `max_events` 约束。

---

### 4.3 五轴正交性与冲突校验规则

- **FR-11（状态正交与重叠检测）**：
  - 系统在每条有向物理边 `(src, dst)` 上维护 5 个彼此独立的执行通道（axis）：`bandwidth`、`loss`、`delay`、`down`（对应 `hard`）、`blackhole`。
  - 方向映射：`direction: "forward"` 占用有向边 `(src, dst)`；`direction: "both"` 同时占用 `(src, dst)` 与 `(dst, src)`。
  - 冲突与排序规则：
    1. **同轴同方向互斥**：同一 `(axis, directed_edge)` 上的任意两个展开窗口不可重叠（`next_start < prev_end` 报错，错误信息指明冲突的双边 `fault_id`、有向边及轴类型）；
    2. **背靠背无缝衔接**：允许 `next_start == prev_end`；排序键为 `(time_ns, action_order, rule_index)`，其中 `recover (0)` 严格先于 `inject (1)` 执行，确保无缝交接；
    3. **跨轴与反向自由叠加**：不同 `axis` 或同一物理链路的相反方向允许任意重叠（例如 `0 -> 2` 降速的同时叠加 `2 -> 0` 延迟抖动，或 `blackhole` 叠加 `loss`，或 `down(hard)` 叠加 `bandwidth` 降级）。

---

### 4.4 RDMA 超时重传与滚动事件泵

- **FR-12（IB RTO 重传与故障终止）**：
  - 启用 RTO 时，发送端每发包挂起 RTO 定时器；每当 `snd_una` 向前推进时，刷新截止时间并清零重试计数 `m_rtoCount`。
  - 接收端在 RTO 启用时，对重复到达的数据包重新发送 ACK，避免最终 ACK 丢失导致死锁。
  - 定时到期且无确认推进时，`m_rtoCount` 加 1：
    - 若 `m_rtoCount > ib_retry_cnt`，向 `stderr` 输出 `ERROR: RDMA retry count exceeded: ...` 并以非零退出码终止仿真；
    - 若未超限且当前存在有效路由，执行 Go-Back-N 回退（`RecoverQueue`）并触发重发；若当前无路由（如处于分区期间），仍消耗重试计数并继续等待恢复或重试耗尽。
  - QP 完成时必须调用 `Simulator::Remove(qp->m_rtoEvent)` 移除定时器（严禁使用 `Cancel`），防止残余定时事件将终态仿真时钟向后拉偏。
- **FR-13（滚动事件泵与退出清理）**：
  - `LinkFaultInjector::Pump()` 每次仅将时间戳满足 `event.time_ns <= now + pump_window_ns` 的事件插入 ns-3 事件队列，并在仍有后续事件时递归预约下一次 `pump_window_ns` 后的唤醒。
  - 由此避免远期故障事件在推理请求全部结束后被事件循环弹出，保证终态时钟量化误差不超过 `pump_window_ns`（默认 `1 ms`）。
  - 仿真结束调用 `LinkFaultInjector::Shutdown()`，移除未触发的泵定时事件，刷新并关闭 `faults.csv`。

---

## 5. 接口与数据协议规格

### 5.1 配置 Schema 字段表

#### 5.1.1 顶层对象 `ns3.fault_injection`

| 字段名 | 类型 | 必填 | 默认值 | 取值范围 / 约束 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `enabled` | `bool` | 否 | `true` | `true` / `false` | 全局故障注入总开关 |
| `seed` | `int` | 否 | `0` | `0 <= seed <= 2^64 - 1` | 确定性随机流全局种子 |
| `on_partition` | `string` | 否 | `"warn"` | `"warn"` \| `"error"` | 断链导致 NPU 分区时的处理策略 |
| `pump_window_ns` | `int` | 否 | `1000000` | `1000 <= v <= 100000000` | 滚动事件泵预投递窗口（ns） |
| `max_events` | `int` | 否 | `100000` | `1 <= v <= 10000000` | 展开后最大允许总事件数 |
| `rto` | `object` | 否 | 见下表 | `{enabled, ib_timeout, ib_retry_cnt}` | RDMA 本地 ACK 超时策略 |
| `faults` | `list[object]` | 是（启用时） | `[]` | 规则对象数组 | 故障规则列表 |

`rto` 子对象：

| 字段名 | 类型 | 必填 | 默认值 | 取值范围 / 约束 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `enabled` | `bool` | 否 | 存在有效事件时 `true` | `true` / `false` | 是否启用 IB 本地 ACK 超时 |
| `ib_timeout` | `int` | 否 | `20` | `1 <= v <= 31` | 超时指数（$4.096\ \mu\text{s} \times 2^v$） |
| `ib_retry_cnt` | `int` | 否 | `7` | `0 <= v <= 7` | 最大重试次数 |

#### 5.1.2 单条故障规则 `ns3.fault_injection.faults[]`

| 路径 | 类型 | 必填 | 默认值 | 取值范围 / 约束 |
| --- | --- | --- | --- | --- |
| `id` | `string` | 否 | `fault_{i}` | 正则 `^[A-Za-z0-9_.-]{1,64}$`，列表内唯一 |
| `enabled` | `bool` | 否 | `true` | 单条规则开关 |
| `target.link` | `[int, int]` | 与 `links` 二选一 | 无 | 已配置的物理链路端点 `[src, dst]` |
| `target.links` | `list[[int, int]]` | 与 `link` 二选一 | 无 | 非空物理链路列表 |
| `target.direction` | `string` | 否 | `"both"` | `"both"` \| `"forward"`（`down/hard` 仅支持 `"both"`） |
| `effect.type` | `string` | 是 | 无 | `"bandwidth"` \| `"loss"` \| `"delay"` \| `"down"` |
| `effect.bandwidth_gbps` | `float` | `bandwidth` 二选一 | 无 | `> 0`，decimal Gbit/s |
| `effect.scale` | `float` | `bandwidth` / `delay` 二选一 | 无 | `> 0`，相对初始值的倍率 |
| `effect.error_rate` | `float` | `loss` 必填 | 无 | `0 < error_rate <= 1` |
| `effect.delay_ns` | `int` | `delay` 二选一 | 无 | `0 <= delay_ns <= 2^63 - 1` |
| `effect.jitter_ns` | `int` | 否（仅 `delay`） | `0` | `0 <= jitter_ns <= 2^63 - 1` |
| `effect.mode` | `string` | 否（仅 `down`） | `"hard"` | `"hard"` \| `"blackhole"` |
| `schedule.mode` | `string` | 否 | `"window"` | `"window"` \| `"periodic"` |
| `schedule.start_ns` | `int` | 是 | 无 | `0 <= start_ns <= 2^63 - 1` |
| `schedule.end_ns` | `int` | 否（仅 `window`） | 无 | `start_ns < end_ns <= 2^63 - 1`，与 `duration_ns` 互斥 |
| `schedule.duration_ns` | `int` | 否（仅 `window`） | 无 | `>= 1`，与 `end_ns` 互斥 |
| `schedule.on_duration_ns` | `int` | `periodic` 必填 | 无 | `>= 1` |
| `schedule.period_ns` | `int` | `periodic` 必填 | 无 | `period_ns > on_duration_ns` |
| `schedule.count` | `int` | `periodic` 二选一 | 无 | `>= 1`，与 `until_ns` 互斥 |
| `schedule.until_ns` | `int` | `periodic` 二选一 | 无 | `> start_ns`，与 `count` 互斥 |

### 5.2 完整配置示例

```json
{
  "ns3": {
    "switches": [2, 3],
    "links": [
      {"src": 0, "dst": 2, "bandwidth_gbps": 200, "latency_ns": 1000},
      {"src": 0, "dst": 3, "bandwidth_gbps": 200, "latency_ns": 1000},
      {"src": 1, "dst": 2, "bandwidth_gbps": 200, "latency_ns": 1000},
      {"src": 1, "dst": 3, "bandwidth_gbps": 200, "latency_ns": 1000}
    ],
    "fault_injection": {
      "enabled": true,
      "seed": 42,
      "on_partition": "warn",
      "pump_window_ns": 1000000,
      "max_events": 100000,
      "rto": {
        "enabled": true,
        "ib_timeout": 14,
        "ib_retry_cnt": 7
      },
      "faults": [
        {
          "id": "link02_bw_drop",
          "target": {"link": [0, 2], "direction": "both"},
          "effect": {"type": "bandwidth", "bandwidth_gbps": 20},
          "schedule": {"mode": "window", "start_ns": 500000000, "duration_ns": 1000000000}
        },
        {
          "id": "link13_fwd_loss",
          "target": {"link": [1, 3], "direction": "forward"},
          "effect": {"type": "loss", "error_rate": 0.001},
          "schedule": {"mode": "window", "start_ns": 1000000000, "end_ns": 2000000000}
        },
        {
          "id": "link03_delay_jitter",
          "target": {"link": [0, 3], "direction": "forward"},
          "effect": {"type": "delay", "delay_ns": 50000, "jitter_ns": 10000},
          "schedule": {"mode": "window", "start_ns": 1200000000, "duration_ns": 600000000}
        },
        {
          "id": "link02_flap",
          "target": {"link": [0, 2], "direction": "both"},
          "effect": {"type": "down", "mode": "hard"},
          "schedule": {
            "mode": "periodic",
            "start_ns": 2500000000,
            "on_duration_ns": 50000000,
            "period_ns": 200000000,
            "count": 4
          }
        },
        {
          "id": "link12_uni_blackhole",
          "enabled": false,
          "target": {"link": [1, 2], "direction": "forward"},
          "effect": {"type": "down", "mode": "blackhole"},
          "schedule": {"mode": "window", "start_ns": 3000000000, "duration_ns": 200000000}
        }
      ]
    }
  }
}
```

### 5.3 前后端事件文件协议（`ns3/faults.txt`）

固定 **9 列**空格分隔，按 `(time_ns, action_order, rule_index)` 升序排列（同时间戳下 `recover` 先于 `inject`）：

```text
<time_ns> <fault_id> <action> <kind> <direction> <src> <dst> <param1> <param2>
```

| 列号 | 字段 | 取值说明 |
| --- | --- | --- |
| 1 | `time_ns` | 绝对仿真时间（uint64 ns） |
| 2 | `fault_id` | 规则唯一标识 |
| 3 | `action` | `inject` \| `recover` |
| 4 | `kind` | `bandwidth` \| `loss` \| `delay` \| `down` \| `blackhole` |
| 5 | `direction` | `both` \| `forward` |
| 6 | `src` | 源节点 ID（uint32） |
| 7 | `dst` | 目的节点 ID（uint32） |
| 8 | `param1` | `bandwidth`: 目标线速（整数 bit/s）；`loss`: 概率（浮点 `repr`）；`delay`: 传播延迟（整数 ns）；`down`/`blackhole`: `0` |
| 9 | `param2` | `delay`: 抖动幅度（整数 ns）；其余类型固定 `0` |

示例：
```text
500000000 link02_bw_drop inject bandwidth both 0 2 20000000000 0
1000000000 link13_fwd_loss inject loss forward 1 3 0.001 0
1200000000 link03_delay_jitter inject delay forward 0 3 50000 10000
1500000000 link02_bw_drop recover bandwidth both 0 2 200000000000 0
1800000000 link03_delay_jitter recover delay forward 0 3 1000 0
2000000000 link13_fwd_loss recover loss forward 1 3 0.0 0
```

### 5.4 审计日志协议（`ns3/output/faults.csv`）

固定 **9 列**标准 CSV，仅记录实际执行到的事件（仿真提前结束时，未到达时间的未来事件不会写入日志）：

```csv
time_ns,fault_id,action,kind,direction,src,dst,param1,param2
500000000,link02_bw_drop,inject,bandwidth,both,0,2,20000000000,0
1000000000,link13_fwd_loss,inject,loss,forward,1,3,0.001,0
1200000000,link03_delay_jitter,inject,delay,forward,0,3,50000,10000
1500000000,link02_bw_drop,recover,bandwidth,both,0,2,200000000000,0
```

### 5.5 `ns3/config.txt` 控制键

| Key | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `FAULT_FILE` | path | 空 | 9 列事件文件路径（仅存在有效事件时写入） |
| `FAULT_LOG_FILE` | path | 空 | 9 列审计日志路径 |
| `FAULT_SEED` | uint64 | `0` | 故障随机流全局种子 |
| `FAULT_PUMP_WINDOW_NS` | uint64 | `1000000` | 滚动事件泵预投递步长（ns） |
| `IB_TIMEOUT` | uint32 | 无故障 `0` / 有故障 `20` | RDMA 本地 ACK 超时指数（`0` 禁用，`1..31` 启用） |
| `IB_RETRY_CNT` | uint32 | `7` | RDMA 最大重传次数（`0..7`） |

### 5.6 `network_manifest.json` 故障元数据

```json
{
  "fault_injection": {
    "enabled": true,
    "seed": 42,
    "on_partition": "warn",
    "pump_window_ns": 1000000,
    "rto": {"enabled": true, "ib_timeout": 14, "ib_retry_cnt": 7},
    "total_events": 14,
    "faults": [
      {
        "id": "link02_flap",
        "enabled": true,
        "target": {"links": [[0, 2]], "direction": "both"},
        "effect": {"type": "down", "mode": "hard"},
        "schedule": {
          "mode": "periodic",
          "start_ns": 2500000000,
          "on_duration_ns": 50000000,
          "period_ns": 200000000,
          "count": 4
        },
        "expanded_windows": 4
      }
    ]
  }
}
```

### 5.7 校验与错误处理矩阵

| 阶段 | 异常条件 | 处理动作 | 预期提示要点 |
| --- | --- | --- | --- |
| 前端入口 | 非 `ns3` 后端且 `fault_injection.enabled == true` | `WARNING` 并跳过 | 明确提示当前后端忽略 `ns3.fault_injection` |
| 前端编译 | 未知字段、参数越界、互斥字段冲突、`id` 非法或重复 | `ValueError` 阻断 | 精准定位规则 `id` 及字段路径 |
| 前端编译 | `target` 中存在未配置的物理链路 | `ValueError` 阻断 | 指明规则 `id` 与非法链路 `[src, dst]` |
| 前端编译 | `effect.type == "down"` 且 `mode == "hard"` 指定 `direction == "forward"` | `ValueError` 阻断 | 提示 `hard` 仅支持 `both`，单向黑洞请使用 `mode: "blackhole"` |
| 前端编译 | 同轴同有向边窗口重叠（含跨规则/跨周期） | `ValueError` 阻断 | 指明冲突的规则 `id` 对、有向边与执行轴 |
| 前端编译 | 展开事件总数超出 `max_events` | `ValueError` 阻断 | 提示实际展开数与上限值 |
| 前端编译 | 同时在 `rto` 与 `ns3.config` 设置 `IB_TIMEOUT` / `IB_RETRY_CNT` | `ValueError` 阻断 | 提示使用 `ns3.fault_injection.rto` 单一入口 |
| 前端编译 | `down(hard)` 导致 NPU 分区 | 按 `on_partition` 执行 `WARNING` 或 `ValueError` | 输出导致分区的链路端点与 `link_class` |
| 后端启动 | `FAULT_FILE` 缺失、列数错误、时间戳逆序、未知枚举或链路不存在 | `std::runtime_error` 退出 | 输出错误行号与内容 |
| 后端运行 | 自定义 `KMIN/KMAX/PMAX_MAP` 缺少目标带宽档位 | `std::runtime_error` 退出 | 输出缺失的速率（bps） |
| 后端运行 | 任意 QP 连续 `ib_retry_cnt + 1` 次超时无进展 | 打印错误并 `exit(1)` | 输出 `ERROR: RDMA retry count exceeded` 及 QP 详情 |

---

## 6. 非功能性需求

1. **零侵入性**：未配置故障或 `enabled: false` 时，不引入任何事件调度、随机流变更或计算开销，既有回归基线（`serving/validate.sh`）保持 bit-exact 一致。
2. **确定性与可复现性**：相同拓扑与 `seed` 下多次运行必须产生完全一致的仿真时钟、丢包序列、抖动轨迹与输出 CSV；变更 `seed` 可稳定产生不同的随机实现。
3. **时钟精度保障**：终态时钟量化偏差严格受限于 `pump_window_ns`（默认 `≤ 1 ms`）；QP 完成强制 `Simulator::Remove` RTO 事件；退出时销毁未触发泵事件。
4. **可扩展预留**：Schema 在 `target` 下预留并行子链路过滤（如 `port_indices`）与拓扑属性选择器（如 `selector`）扩展位，在 `effect(loss)` 下预留突发丢包模型扩展位，后续迭代不破坏现有字段契约。

---

## 7. 验收标准与测试用例矩阵

### 7.1 前端单元测试验收（`serving/tests/test_ns3_faults.py`）

| 编号 | 测试场景 | 预期结果 |
| --- | --- | --- |
| UT-01 | 全局 `enabled: false` 与单条 `enabled: false` | 全局关闭时不生成 `faults.txt` 且不注入 RTO；单条关闭时仅跳过该规则 |
| UT-02 | 非 `ns3` 后端运行含启用故障的配置 | 输出 `WARNING` 并忽略故障，不报错阻断 |
| UT-03 | `bandwidth` 绝对值与倍率校验及 ECN Map 补全 | `bandwidth_gbps` 与 `scale` 互斥校验通过；目标速率自动并入 `KMIN/KMAX/PMAX_MAP` |
| UT-04 | `delay` 与 `jitter_ns` 参数校验 | `delay_ns` 与 `scale` 互斥校验通过；恢复事件还原拓扑初始延迟且 `jitter_ns=0` |
| UT-05 | `down` 模式与方向校验 | `hard` + `forward` 报错；`blackhole` 支持 `both` 与 `forward` |
| UT-06 | `schedule` 两种模式与上限保护 | `window` 中 `end_ns`/`duration_ns` 互斥；`periodic` 中 `count`/`until_ns` 互斥、`period_ns > on_duration_ns`、超 `max_events` 报错 |
| UT-07 | 多链路 `target.links` 与五轴 × 有向边冲突检测 | 同轴同方向重叠报错并标出 `fault_id`；反向或跨轴重叠放行；`blackhole` 与 `loss` 可叠加；同刻 `recover` 先于 `inject` |
| UT-08 | `on_partition` 策略与 `rto` 冲突检测 | `"warn"` 告警放行、`"error"` 阻断报错；`rto` 与 `ns3.config.IB_*` 冲突报错 |
| UT-09 | 9 列 `faults.txt` 与 `network_manifest.json` 输出 | 格式、排序与元数据摘要严格符合第 5.3 / 5.6 节规格 |

### 7.2 端到端仿真集成验收（ns-3 后端）

> 建议使用 `workloads/fault_test_30.jsonl`，分别在双交换机冗余拓扑与四节点分层拓扑（`configs/cluster/four_node_moe_tp2dp4ep8_tiered.json`）上执行验收。

| 编号 | 测试场景 | 预期观测与验收标准 |
| --- | --- | --- |
| IT-01 | 无故障 / `enabled: false` 基线对照 | 不生成故障文件，仿真结果与纯净基线完全一致 |
| IT-02 | 双向/单向 `bandwidth`（绝对值与倍率） | `port_bandwidth.csv` 目标方向端口速率在窗口内降至目标值并按期恢复；单向模式下反向速率不变 |
| IT-03 | 双向/单向 `loss` 与 `seed` 复现性 | 同 `seed` 重复运行 `Total clocks` 与 `fct.txt` 完全一致；更换 `seed` 产生不同轨迹；触发 RTO 重传后成功完成 |
| IT-04 | 双向/单向 `delay` + `jitter_ns` 与 FIFO 保序 | `fct.txt` 流完成时间随延迟增加而升高；高频抖动下无虚假乱序 NACK；窗口结束后恢复原延迟 |
| IT-05 | 冗余拓扑 `down(hard)` 绕行与恢复 | 断链后流量切换至备用交换机且所有请求完成；`recover` 后路由恢复均衡 |
| IT-06 | `down(blackhole)` 单向黑洞叠加 `loss` | 不触发路由重算；黑洞期间单向 100% 丢包，恢复后同方向仍在窗口内的 `loss` 概率保持生效 |
| IT-07 | 瞬时分区自愈 vs 永久分区 RTO 耗尽 | 瞬时分区在 `recover` 后自愈完成；永久分区在 `ib_retry_cnt + 1` 次超时后非零退出并打印 `RDMA retry count exceeded` |
| IT-08 | `periodic` 链路闪断 | `faults.csv` 精确记录带同一 `fault_id` 的 `2 * count` 条成对 `inject`/`recover` 事件 |
| IT-09 | 远期未触发故障时钟隔离与资源清理 | 远期故障不拉长 `Total clocks`（误差 `≤ pump_window_ns`），且不会出现在 `faults.csv` 中 |
