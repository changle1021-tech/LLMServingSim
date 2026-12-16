# LLMServingSim 使用指南

- [1. 环境准备与代码获取](#1-环境准备与代码获取)
- [2. 构建](#2-构建)
  - [2.1 准备仿真环境](#21-准备仿真环境)
  - [2.2 编译 Chakra 与 ASTRA-Sim 后端](#22-编译-chakra-与-astra-sim-后端)
  - [2.3 验证编译产物](#23-验证编译产物)
  - [2.4 准备 GPU 环境（可选）](#24-准备-gpu-环境可选)
- [3. 启动服务（WebUI）](#3-启动服务webui)
- [4. 使用方式](#4-使用方式)
  - [4.1 通过 WebUI 使用](#41-通过-webui-使用)
  - [4.2 通过命令行（CLI）运行仿真](#42-通过命令行cli运行仿真)
  - [4.3 离线网络可视化与分析报告（ns-3）](#43-离线网络可视化与分析报告ns-3)
  - [4.4 Profiler、工作负载生成、Bench 与测试](#44-profiler工作负载生成bench-与测试)
- [5. 常用目录与详细文档](#5-常用目录与详细文档)
- [6. 相关仓库](#6-相关仓库)

---

## 1. 环境准备与代码获取

### 运行环境要求

| 场景 | 硬件与系统要求 |
| --- | --- |
| 运行仿真 / 启动 WebUI / 对比已有 Bench 记录 | **仅需 CPU**，Linux（x86_64 / arm64，Windows 可用 WSL2），Docker 或本机环境，建议内存 16 GB+ |
| 采集新硬件或新模型性能（Profiler）/ 实机跑 vLLM Bench | 额外需要 NVIDIA GPU + NVIDIA Container Toolkit + 兼容 CUDA 13.2 的驱动（默认镜像 `vllm/vllm-openai:v0.35.0`），建议内存 32 GB+ |

> 仓库已内置 `H100`、`RTXPRO6000`、`RTX4090` 的性能数据，直接运行仿真无需 GPU。

### 克隆仓库

仓库依赖 `astra-sim`、`chakra`、`ns-3` 等子模块（定制仓库均托管在 `gitlab.sunrise-ai.com:changle/` 的 `Sunrise` 分支），克隆时**必须**带上 `--recurse-submodules`：

```bash
git clone --recurse-submodules -b Sunrise git@gitlab.sunrise-ai.com:changle/LLMServingSim.git
cd LLMServingSim
```

如果之前克隆时漏加了 `--recurse-submodules`，可执行以下命令补全：

```bash
git submodule update --init --recursive
```

### 拉取更新与同步子模块

```bash
git pull origin Sunrise
git submodule sync --recursive
git submodule update --init --recursive
```

更新 `astra-sim/`（含 `chakra`、`ns-3`）后，需要按 [2.2 节](#22-编译-chakra-与-astra-sim-后端) 重新编译。

---

## 2. 构建

### 2.1 准备仿真环境

以下两种方式任选其一。

#### 方式一：Docker 容器（推荐）

仿真环境基于 Docker 镜像 `astrasim/tutorial-micro2024`。`scripts/docker-sim.sh` 会将仓库根目录挂载到容器内的 `/app/LLMServingSim`，并默认（`SIM_AUTO_BUILD=1`）在启动时自动安装依赖、安装 Chakra 并编译缺失的后端。

**交互式启动（映射 WebUI 端口）：**

```bash
SIM_WEBUI_PORT=8765 ./scripts/docker-sim.sh
```

**后台常驻模式启动：**

```bash
SIM_DETACHED=1 SIM_WEBUI_PORT=8765 ./scripts/docker-sim.sh

# 查看准备/编译进度，容器内生成 /tmp/llmsim-sim-ready 后即就绪
docker logs -f servingsim_docker

# 进入容器终端
docker exec -it servingsim_docker bash
```

**自定义预构建镜像：**

可通过 [Dockerfile.sim](Dockerfile.sim) 将依赖与编译好的后端一并打包为镜像：

```bash
# 构建镜像
docker build -f Dockerfile.sim -t llmservingsim:sim .

# 直接运行镜像
docker run -it --rm -p 127.0.0.1:8765:8765 llmservingsim:sim

# 或配合 docker-sim.sh 挂载本地仓库运行
SIM_IMAGE=llmservingsim:sim SIM_WEBUI_PORT=8765 ./scripts/docker-sim.sh
```

**`scripts/docker-sim.sh` 常用环境变量：**

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `SIM_WEBUI_PORT` | 未设置 | 将容器内该端口映射到宿主机 `127.0.0.1:<port>`，启动 WebUI 必须设置 |
| `SIM_DETACHED` | `0` | `0` 为交互式终端；`1` 为后台常驻模式 |
| `SIM_CONTAINER_NAME` | `servingsim_docker` | Docker 容器名称 |
| `SIM_MEMORY` | 无限制 | 限制容器内存与 swap（如 `32g`） |
| `SIM_CPUS` | 无限制 | 限制容器 CPU 核数（如 `8`） |
| `SIM_IMAGE` | `astrasim/tutorial-micro2024` | 仿真器镜像（可指定基于 `Dockerfile.sim` 构建的镜像） |
| `SIM_AUTO_BUILD` | `1` | `1` 启动时自动准备 Chakra 与后端；`0` 跳过 |
| `SIM_BUILD_BACKEND` | `all` | 自动准备的后端范围：`analytical` / `ns3` / `all` |
| `SIM_BUILD_JOBS` | `4` | 自动编译并发数 |

**后续重连或重建容器：**

```bash
# 重新进入已停止的容器
docker start -ai servingsim_docker

# 删除旧容器并重新创建
docker rm -f servingsim_docker
SIM_WEBUI_PORT=8765 ./scripts/docker-sim.sh
```

#### 方式二：本机安装

在 Linux（含 WSL2）上运行安装脚本，会在仓库目录下创建 `.sim-env/` 环境（包含构建工具链、Python 3.10 与依赖），并编译 Chakra 及仿真后端：

```bash
./scripts/setup-sim.sh --backend all --jobs 4 && \
  source .sim-env/activate.sh
```

常用参数：
- `--backend analytical|ns3|all`（默认 `all`）
- `--jobs N`（编译并发数，默认 `4`，内存较小时可设 `2`）
- `--channel URL`（自定义 `conda-forge` 镜像源，默认 `conda-forge`）
- `--env-dir DIR`（指定环境目录，默认 `.sim-env`）
- `--recreate`（重建环境）

> 每次新开终端运行仿真或 WebUI 前，执行 `source .sim-env/activate.sh` 激活环境。
> 若已自行准备好了 **conda Python 3.10** 环境，也可手动安装依赖后按 [2.2 节](#22-编译-chakra-与-astra-sim-后端) 编译：
> ```bash
> conda create -n llmservingsim python=3.10 -y && conda activate llmservingsim
> pip install pyyaml pyinstrument rich pandas==1.5.3 numpy==1.23.5 scipy==1.10.1 matplotlib==3.5.3 fastapi uvicorn
> ```

### 2.2 编译 Chakra 与 ASTRA-Sim 后端

> 使用 `scripts/docker-sim.sh`（默认 `SIM_AUTO_BUILD=1`）或 `scripts/setup-sim.sh` 时会自动执行本节步骤；更新 `astra-sim/`（含 `chakra`、`ns-3`）源码或手动配置环境后可单独运行以下命令重新编译。

进入仿真容器（或已激活 `.sim-env` 环境）后，在仓库根目录执行构建脚本：

```bash
# 推荐：一次安装 Chakra 并编译全部后端（analytical / analytical-ca / ns-3）
./scripts/compile.sh --backend all --jobs 4
```

也可以按需单独编译某个后端：

```bash
# 仅编译解析后端（默认，包含 analytical 和 analytical-ca）
./scripts/compile.sh --backend analytical

# 仅编译 ns-3 包级网络后端
./scripts/compile.sh --backend ns3 --jobs 4

# 若环境中已安装 Chakra，可跳过 pip3 install（适用于非 root 编译）
./scripts/compile.sh --backend all --jobs 4 --skip-chakra-install
```

**编译选项说明：**

| 参数 | 说明 |
| --- | --- |
| `--backend analytical\|ns3\|all` | 选择编译目标，默认 `analytical`（同时产出非拥塞感知和拥塞感知两个解析后端） |
| `--jobs N` | 编译并发数（正整数，默认 `4`，通过 `ASTRA_BUILD_JOBS` 传给 ns-3 构建） |
| `--skip-chakra-install` | 跳过 Chakra 的 `pip3 install .`，直接校验当前环境已可导入 `LLMConverter` |

### 2.3 验证编译产物

编译完成后，检查对应的可执行文件是否存在：

```bash
ls -l \
  astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra \
  astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
  astra-sim/extern/network_backend/ns-3/build/scratch/ns3.42-AstraSimNetwork-optimized
```

各可执行文件与 `--network-backend` 的对应关系：

| `--network-backend` | 对应二进制文件 |
| --- | --- |
| `analytical`（默认） | `astra-sim/build/astra_analytical/build/AnalyticalAstra/bin/AnalyticalAstra` |
| `analytical-ca` | `astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware` |
| `ns3` | `astra-sim/extern/network_backend/ns-3/build/scratch/ns3.42-AstraSimNetwork-optimized` |

### 2.4 准备 GPU 环境（可选）

仅使用仓库已有性能数据运行仿真时，**无需执行本节**。如需采集新硬件/新模型数据或运行真实 vLLM 基准：

```bash
# 方式 1：Docker 启动 vLLM CUDA 13 容器（推荐）
# 可通过 VLLM_GPUS 指定 GPU，访问受限模型时可先 export HF_TOKEN=...
VLLM_GPUS='"device=0,1"' ./scripts/docker-vllm.sh

# 方式 2：宿主机裸机安装（基于 uv 创建 Python 3.14 .venv）
./scripts/install-vllm.sh
```

裸机安装会配对 vLLM 和 PyTorch 的 CUDA 构建。版本选项见 [GPU 环境安装指南](docs/docs/getting-started/installation/vllm.mdx)。

使用 Colab T4 测试采集流程时，支持 FP16 的模型可显式传入 `--dtype float16`。默认 BF16 数据需要支持 BF16 的 GPU。

---

## 3. 启动服务（WebUI）

WebUI 提供基于 FastAPI 的本地可视化配置、任务调度与结果分析服务。

### 启动命令

在仿真容器内（确保启动容器时已通过 `SIM_WEBUI_PORT=8765` 映射端口）或本机已激活 `.sim-env` 环境后，在仓库根目录运行：

```bash
python3 -m webui --host 0.0.0.0 --port 8765 --max-concurrent 8
```

如果容器是以 `SIM_DETACHED=1` 后台运行的，可以直接从宿主机在容器内后台拉起服务：

```bash
docker exec -d servingsim_docker python3 -m webui --host 0.0.0.0 --port 8765 --max-concurrent 8
```

### 访问方式

- 本机浏览器打开：`http://127.0.0.1:8765`
- 远程服务器部署时，建议在本地通过 SSH 端口转发访问：

```bash
ssh -L 8765:127.0.0.1:8765 <user>@<server-host>
```

> **安全提示**：`SIM_WEBUI_PORT` 默认仅绑定宿主机回环地址 `127.0.0.1`。WebUI 会在本地执行仿真与采集命令，请勿直接将其暴露到公网或不可信网络。

### WebUI 启动参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 监听地址；容器内配合 `-p 127.0.0.1:<port>:<port>` 使用时需设为 `0.0.0.0` |
| `--port` | `8765` | 监听端口（需与 `SIM_WEBUI_PORT` 一致） |
| `--max-concurrent` | `8` | 允许同时运行的仿真任务数上限（运行中也可在页面调整） |
| `--runs-root` | `webui_runs` | 任务产物、日志与保存配置快照（`saved/`）的根目录 |

---

## 4. 使用方式

### 4.1 通过 WebUI 使用

打开 `http://127.0.0.1:8765` 后，按左侧导航栏从上到下完成配置并提交仿真：

1. **集群与实例**：从 `configs/cluster/` 加载预设模板或自定义节点数、硬件型号（`H100` / `RTXPRO6000` / `RTX4090`）、模型、显存/CPU/CXL/PIM 参数、并行策略（TP / PP / EP / DP）及 Prefill/Decode 分离配置。
2. **网络拓扑 (ns-3)**：切换网络后端（`analytical` / `analytical-ca` / `ns3`）；使用 `ns3` 时可编辑交换机、NVLink / RDMA 物理链路、拥塞控制模式（`CC_MODE`：DCQCN / HPCC / TIMELY / DCTCP / HPCC-PINT）、多子流切分与 `ns3.nccl` 参数。
3. **链路故障注入**：针对 `ns3` 后端配置运行期链路故障规则（带宽降级、丢包、延迟/抖动、硬断链重路由、黑洞丢包等），或直接引用外部故障配置文件。
4. **运行参数 (CLI)**：配置批处理上限、KV Block 大小、前缀缓存、Chunked Prefill、投机解码等仿真器参数。
5. **工作负载与监控**：选择 `workloads/*.jsonl` 负载文件与请求/会话数量，并可按需启用 `scripts/monitor_run.py` 内存与超时看门狗。
6. **JSON 与命令预览**：
   - 点击校验按钮可调用 `serving/core` 校验完整配置（不启动 ASTRA-Sim）。
   - 支持保存配置快照到 `webui_runs/saved/` 或导出 JSON，不会修改仓库内 `configs/cluster/` 原始文件。
   - 确认预览的 `python3 -m serving ...` 命令无误后直接提交运行。
7. **运行记录与结果查看**：
   - 支持并发队列管理、实时 SSE 日志流（`stdout.log` / `stderr.log`）、关键字过滤、取消与重试任务。
   - 完成后自动展示逐请求延迟汇总（TTFT / TPOT / ITL / E2E），支持浏览下载任务产物与一键生成 `ns3-dashboard.py` HTML 报告。
   - 对于启用通信追踪的 `ns3` 任务，可直接在页面内进行**通信拓扑可视化**：包括逐集合/逐 QP 流检查器、全局物理链路流量时间线以及 KV 传输回放。
8. **性能库管理与算子采集 (Profiler)**：查看本地性能库清单、导入/导出性能包，并支持配置命令在本地、Docker、nerdctl 或 SSH 远程 GPU 节点上发起 Profiler 任务。

### 4.2 通过命令行（CLI）运行仿真

以下命令均在仿真容器的 `/app/LLMServingSim` 根目录执行。

#### 1）快速运行示例

```bash
# 运行默认单节点单实例示例（脚本内附多种特性的示例命令，可按需取消注释）
./serving/run.sh
```

或直接运行 `python3 -m serving`：

```bash
python3 -m serving \
  --cluster-config configs/cluster/single_node_single_instance.json \
  --block-size 16 \
  --dataset workloads/example_trace.jsonl \
  --output outputs/example_single_run.csv \
  --num-reqs 10 \
  --log-interval 1.0
```

#### 2）切换三种网络后端

**`analytical`（默认，快速非拥塞感知解析后端）：**

支持 `--analytical-topology` 选择 `FullyConnected`（默认）、`Ring`、`Switch`、`TwoTierSwitch`：

```bash
python3 -m serving \
  --cluster-config configs/cluster/single_node_tp_pp_instance.json \
  --network-backend analytical \
  --analytical-topology FullyConnected \
  --dataset workloads/example_trace.jsonl \
  --output outputs/analytical_tp_pp.csv \
  --num-reqs 10
```

**`analytical-ca`（拥塞感知解析后端，仅支持 1-D 拓扑）：**

支持 `--ca-topology` 选择 `Switch`（默认）、`Ring`、`FullyConnected`、`TwoTierSwitch`：

```bash
python3 -m serving \
  --cluster-config configs/cluster/h100_llama8b_tp2.json \
  --network-backend analytical-ca \
  --ca-topology Switch \
  --dataset workloads/example_trace.jsonl \
  --output outputs/analytical_ca_tp2.csv \
  --num-reqs 10
```

**`ns3`（包级网络仿真后端，支持显式物理拓扑、监控导出与链路故障注入）：**

```bash
python3 -m serving \
  --cluster-config configs/cluster/four_node_moe_tp2dp4ep8_clos.json \
  --network-backend ns3 \
  --ns3-fault-config configs/faults/clos_faults_example.json \
  --dataset workloads/fault_test_30.jsonl \
  --run-id ns3_clos_demo \
  --keep-inputs \
  --output outputs/ns3_clos_demo.csv \
  --num-reqs 10
```

> 使用 `ns3` 后端时建议指定唯一的 `--run-id` 并加上 `--keep-inputs`，以保留 `astra-sim/inputs/runs/<run-id>/ns3/output/` 下的网络监控与跟踪文件供离线分析。

#### 3）仅校验配置（不启动 ASTRA-Sim）

```bash
python3 -m serving \
  --cluster-config configs/cluster/four_node_moe_tp2dp4ep8_clos.json \
  --network-backend ns3 \
  --ns3-fault-config configs/faults/clos_faults_example.json \
  --validate-only
```

#### 4）带资源监控看门狗运行（可选）

大规模 `ns3` 仿真建议通过 `scripts/monitor_run.py` 限制进程树 RSS 与宿主机剩余内存：

```bash
python3 scripts/monitor_run.py \
  --output outputs/resources.csv \
  --max-rss-gib 48 --min-available-gib 128 -- \
  python3 -m serving \
    --cluster-config configs/cluster/single_node_single_instance.json \
    --dataset workloads/example_trace.jsonl \
    --output outputs/monitored_run.csv \
    --num-reqs 10
```

#### 5）常用 CLI 参数速查

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--cluster-config` | `configs/cluster/single_node_single_instance.json` | 集群拓扑、硬件、实例与 `ns3` 配置文件路径 |
| `--dataset` | `None` | 请求负载 `.jsonl` 文件路径（自动识别普通请求与 Agentic 会话） |
| `--output` | `None` | 逐请求指标 CSV 输出路径（支持 `{run_id}` 占位符） |
| `--num-reqs` | `0` | 从数据集中加载的条目数（`0` 表示全部加载） |
| `--network-backend` | `analytical` | 网络后端：`analytical` / `analytical-ca` / `ns3` |
| `--analytical-topology` | `FullyConnected` | `analytical` 后端拓扑：`FullyConnected` / `Ring` / `Switch` / `TwoTierSwitch` |
| `--ca-topology` | `Switch` | `analytical-ca` 后端拓扑：`Switch` / `Ring` / `FullyConnected` / `TwoTierSwitch` |
| `--ns3-fault-config` | `None` | 独立 `ns3.fault_injection` JSON 路径（覆盖集群配置内规则） |
| `--run-id` | 自动生成 | 本次运行唯一标识，中间文件写入 `astra-sim/inputs/runs/<run-id>/` |
| `--keep-inputs` | 关闭 | 仿真结束后保留 ASTRA-Sim 输入及 `ns3/output/` 产物 |
| `--save-trace-text` | 关闭 | 额外输出可读文本 trace（隐含 `--keep-inputs`，体积较大） |
| `--block-size` | 跟随性能库 | KV Cache 块大小（混合模型建议省略，自动使用性能库记录值） |
| `--max-num-seqs` | `128` | 单批最大并发序列数（`0` 表示不限制） |
| `--max-num-batched-tokens` | `2048` | 单迭代总 token 预算上限 |
| `--enable-prefix-caching` / `--no-enable-prefix-caching` | 开启 | 是否启用前缀缓存（配合 `--enable-prefix-sharing`、`--prefix-storage CPU\|CXL` 使用） |
| `--enable-chunked-prefill` / `--no-enable-chunked-prefill` | 开启 | 是否启用 Chunked Prefill |
| `--enable-attn-offloading` | 关闭 | 启用 PIM 注意力卸载（需配合 PIM 集群配置） |
| `--num-speculative-tokens` | `0` | 投机解码草稿长度 `N`（可配合 `--spec-acceptance-rate`） |
| `--log-interval` | `1.0` | 吞吐量与显存状态日志输出间隔（仿真秒） |
| `--log-level` | `WARNING` | 日志级别：`WARNING` / `INFO` / `DEBUG` |
| `--validate-only` | 关闭 | 仅校验配置合法性，不启动 ASTRA-Sim |

查看全部参数可执行 `python3 -m serving --help`。

#### 6）仿真输出说明

- **逐请求 CSV**（`--output` 指定）：包含 `instance id`、`request id`、`model`、`input`、`output`、`arrival`、`end_time`、`latency`、`queuing_delay`、`TTFT`、`TPOT`、`ITL` 等列。
- **中间输入与网络监控产物**（加 `--keep-inputs` 时保留在 `astra-sim/inputs/runs/<run-id>/`）：包含生成的 Chakra `.et` 图、网络/系统配置，以及 `ns3` 后端产出的 `ns3/output/`（`port_bandwidth.csv`、`qp_rate.csv`、`network_stats.json`、包跟踪与通信跟踪文件等）。

### 4.3 离线网络可视化与分析报告（ns-3）

当 `ns3` 仿真通过 `--keep-inputs` 保留了运行目录（例如 `astra-sim/inputs/runs/ns3_clos_demo`）后，可使用以下脚本生成离线分析图表：

```bash
# 1. 生成一体化交互式 HTML 仪表盘（默认输出到 <run-dir>/ns3/output/dashboard.html）
#    首次构建会自动下载并校验 ECharts / Dagre；离线环境可通过 --echarts-js / --dagre-js 指定本地文件
python3 scripts/ns3-dashboard.py astra-sim/inputs/runs/ns3_clos_demo

# 可指定时间窗口（毫秒）或对比另一份 serving CSV
python3 scripts/ns3-dashboard.py astra-sim/inputs/runs/ns3_clos_demo \
  --window-ms 10 \
  --serving-csv outputs/ns3_clos_demo.csv \
  --output outputs/ns3_clos_dashboard.html

# 2. 仅生成端口带宽与 QP 速率交互式 HTML 图（纯 Python 标准库，无外部依赖）
python3 scripts/ns3-network-plots.py astra-sim/inputs/runs/ns3_clos_demo/ns3/output

# 3. 批量生成 HTML 图与 PNG 分析图（GPU 通信矩阵、FCT、链路负载等）
python3 scripts/comm-plots.py astra-sim/inputs/runs/ns3_clos_demo/ns3/output
```

### 4.4 Profiler、工作负载生成、Bench 与测试

#### 硬件与模型性能采集（Profiler，需 GPU 环境）

仓库 `profiler/perf/` 已内置 `H100`、`RTXPRO6000`、`RTX4090` 下的多款模型性能数据（包括 Llama-3.1-8B、Qwen3-32B、Qwen3-30B-A3B、Qwen3.8-27B、DeepSeek-V3.2-Exp、DeepSeek-V4.1-Flash、GLM-5、GLM-5.3-Flash、MiniMax-M3 等）。如需采集新模型或新硬件，在 vLLM GPU 容器中运行：

```bash
# 方式 1：编辑模板脚本里的模型，用自选标签命名采集输出
HARDWARE=my_gpu ./profiler/profile.sh

# 方式 2：直接调用 CLI
python3 -m profiler profile meta-llama/Llama-3.1-8B --hardware H100 --tp 1,2
```

#### 工作负载生成

```bash
# 在 vLLM 环境或具备 tokenizer 的环境中生成 JSONL 负载
python3 -m workloads.generators --help
```

#### 真实 vLLM 基准与仿真精度对比（Bench）

```bash
# 1. 在 vLLM GPU 环境中录制真实运行数据
./bench/bench.sh

# 2. 在仿真器 CPU 容器中对比录制结果与仿真结果
./bench/validate.sh
```

多机 vLLM 基准测试参见 [bench_multinode/README.md](bench_multinode/README.md)。

#### 回归验证与单元测试

在仿真容器内执行：

```bash
# 全场景仿真回归校验
./serving/validate.sh

# WebUI 单元测试
python3 -m unittest webui.tests.test_webui -v
```

---

## 5. 常用目录与详细文档

| 目录 / 文档 | 说明 |
| --- | --- |
| [webui/README.md](webui/README.md) | WebUI 架构、功能详情与测试 |
| [serving/README.md](serving/README.md) | 仿真器核心模块与调度机制 |
| [configs/cluster/README.md](configs/cluster/README.md) | 集群配置 JSON 字段说明与示例 |
| [workloads/README.md](workloads/README.md) | 负载 JSONL 格式（普通请求与 Agentic 会话）与生成器 |
| [scripts/README.md](scripts/README.md) | 构建、容器、资源看门狗与 ns-3 绘图脚本说明 |
| [profiler/README.md](profiler/README.md) | 算子级性能采集与性能库结构说明 |
| [bench/README.md](bench/README.md) | 单机 vLLM 基准录制与仿真对比 |
| [bench_multinode/README.md](bench_multinode/README.md) | 多机 Ray + RDMA vLLM 基准测试 |
| [docs/docs/simulator/ns3-backend.md](docs/docs/simulator/ns3-backend.md) | ns-3 物理拓扑、拥塞控制、多子流与链路故障注入完整文档 |
| [docs/docs/reference/cli-flags.md](docs/docs/reference/cli-flags.md) | 仿真器完整 CLI 参数参考 |
| [docs/docs/reference/cluster-config.md](docs/docs/reference/cluster-config.md) | 集群配置文件完整字段参考 |

---

## 6. 相关仓库

LLMServingSim 2.0 的主仓库及其定制子模块均托管在 `gitlab.sunrise-ai.com:changle/`，统一使用 `Sunrise` 分支，由 `.gitmodules` 固定。

| 仓库 | 路径 | 说明 | 链接 |
| --- | --- | --- | --- |
| LLMServingSim 2.0 | `/` | 仿真器主仓库（Python 前端、Profiler、Bench、WebUI） | <https://gitlab.sunrise-ai.com/changle/llmservingsim> |
| astra-sim | `astra-sim/` | ASTRA-Sim C++ 后端（analytical / analytical-ca / ns-3 驱动） | <https://gitlab.sunrise-ai.com/changle/astra-sim> |
| chakra | `astra-sim/extern/graph_frontend/chakra` | Chakra 执行图转换（`llm_converter.py`，生成 `.et` 文件） | <https://gitlab.sunrise-ai.com/changle/chakra> |
| ns-3 | `astra-sim/extern/network_backend/ns-3` | ns-3 包级网络后端（RDMA、拥塞控制、链路故障注入、通信追踪） | <https://gitlab.sunrise-ai.com/changle/ns-3> |

其余子模块保持指向其上游开源仓库：

| 仓库 | 路径 | 链接 |
| --- | --- | --- |
| astra-memory-analytical | `astra-sim/extern/memory_backend/analytical` | <https://github.com/casys-kaist/astra-memory-analytical> |
| astra-network-analytical | `astra-sim/extern/network_backend/analytical` | <https://github.com/casys-kaist/astra-network-analytical> |
| csg-htsim | `astra-sim/extern/network_backend/csg-htsim` | <https://github.com/Broadcom/csg-htsim> |
| fmt | `astra-sim/extern/helper/fmt` | <https://github.com/fmtlib/fmt> |
| spdlog | `astra-sim/extern/helper/spdlog` | <https://github.com/gabime/spdlog> |

> 修改 `chakra` 或 `ns-3` 后需先推送子模块，再推送父仓库，并重新安装 Chakra、重新编译后端（见 [2.2 节](#22-编译-chakra-与-astra-sim-后端)）。
