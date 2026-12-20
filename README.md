# InferLab

> 面向本地大模型的性能实验、硬件剖析、自动调优与跨机对比平台 —— 本地 AI 的 **CPU-Z + 3DMark + Roofline** 性能工程工具链。

InferLab 围绕本地 GGUF 推理提供完整的闭环工作流：从硬件识别、模型适配估算、标准化基准测试（**E001–E007**）、CPU/GPU 底层微基准与 Roofline 瓶颈诊断，到贝叶斯自动调优与脱敏排行榜对比，既提供桌面 / 远程 Web 控制台，也提供完全可重复的命令行工具链（CLI）。

## 特性亮点

- **全栈硬件与推理感知**：自动检测 CPU 混合核拓扑（P-Core / E-Core）、SIMD 指令集、DDR 内存规格与理论带宽、L1/L2/L3 缓存层级，以及 NVIDIA GPU 架构、显存与实时功耗/温度/降频遥测。
- **双端原生微基准探针**：
  - **CPU**：C++17 / OpenMP / AVX2 探针（[core/inferlab_probe.cpp](core/inferlab_probe.cpp)），实测多核内存带宽、Cache 层级带宽/指针追踪延迟与 FP32 FMA 算力（无编译器时自动降级 NumPy）。
  - **GPU**：独立子进程 CUDA / NVRTC / cuBLAS 探针（[core/inferlab_gpu.cu](core/inferlab_gpu.cu)），无需宿主 C++ 编译器即可实测显存带宽、L1/L2/Shared 缓存、FP32/TF32/FP16/BF16/INT8 多精度峰值与 PCIe 双向传输带宽。
- **标准化基准测试与严谨对照**：覆盖单机 CPU 线程扩展、单卡标准推理、混合卸载、Batch 扫描、长上下文预填验证、多用户并发压测与多卡扩展（E001–E007），支持多实验基线对照、误差棒展示与多变量归因提示。
- **可复现与隐私优先**：默认仅监听本机回环地址 `127.0.0.1`，原始日志、参数与模型 SHA-256 完整留存，支持跨机同配置复跑与报告 `diff`；排行榜发布前自动脱敏本地路径、主机名与用户名。

## 环境要求

| 依赖 | 说明 |
|---|---|
| **Python 3.10+** | 后端服务与 CLI 运行环境，依赖见 [requirements.txt](requirements.txt) |
| **Node.js 20+ / npm** | 构建 Web 控制台前端（Linux 仅用 CLI 或 `--headless` API 模式时可不安装） |
| **`llama.cpp`（`llama-bench`）** | 推理测量后端；Linux 执行 `./inferlab.sh bootstrap` 可自动安装固定版 `b12977`，Windows 将发行版放入 `.tools/<build>/` 或设置 `INFERLAB_BENCH`。运行 **E006 多用户并发** 需同目录下包含 `llama-server` |
| **C++ 编译器（可选）** | `g++` / `clang++`（或 Windows MinGW / MSVC），用于编译原生 CPU 硬件微基准探针 |
| **NVIDIA 驱动 + CUDA Toolkit（可选）** | 运行 GPU 基准需可识别 NVIDIA 显卡的驱动与 CUDA / Vulkan 版 `llama-bench`；运行 GPU 原生微基准（`gpu probe`）需加载 CUDA 驱动、NVRTC 与 cuBLAS |

## 快速开始

### Windows 桌面界面

1. 从 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下载对应平台（CPU / Vulkan / CUDA）的发行包，解压到仓库根目录的 `.tools/<build>/`（或通过环境变量 `INFERLAB_BENCH` 指向 `llama-bench.exe`）。
2. 双击 [Start-InferLab.cmd](Start-InferLab.cmd)（默认打开 `http://127.0.0.1:8765/`）。脚本会自动创建 `.venv`、安装 Python 依赖、构建前端并启动本地服务。

### Linux 服务器一键部署与自检

支持 Ubuntu 22.04 / 24.04 x86_64（一等支持，其他 glibc Linux 可通过离线包或手动配置后端使用）：

```bash
# 1. 一键部署：Python 依赖、原生 CPU 探针、固定版 llama.cpp（按驱动自动选 CPU / Vulkan / CUDA 12.8 / 13.5）
./inferlab.sh bootstrap

# 2. 查看硬件档位、推荐模型与推理参数
./inferlab.sh recommend

# 3. 下载推荐模型、完成实测并脱敏入榜（--include-smoke 附带 0.5B 跨机基准锚点）
./inferlab.sh autopilot --include-smoke --publish

# 4. 启动 Web 控制台（默认仅监听 127.0.0.1，推荐用 SSH 隧道访问）
./start-server.sh --port 8765
# 在本机建立隧道后浏览器访问 http://127.0.0.1:8765/
ssh -L 8765:127.0.0.1:8765 user@host
```

> **部署与安全提示**
> - `bootstrap` 固定 `llama.cpp` `b12977` 并校验文件大小与 SHA-256，支持 `--dry-run`、`--deps-only`、`--offline --from <离线包目录>` 与 `--github-mirror`。
> - 确需远程直连 Web 控制台时，必须同时指定 `--host 0.0.0.0 --allow-remote`；**远程模式没有内置账号或鉴权**，请仅在可信网络或防火墙后使用。使用域名访问需额外配置 `--allowed-host` 或 `INFERLAB_ALLOWED_HOSTS`（IP 字面量始终允许）。详见 [docs/server-adaptation.md](docs/server-adaptation.md)。

## 核心模块

### 1. 服务器自检与硬件推荐（`#autopilot`）

- **`bootstrap`**：识别发行版、架构、GPU 与驱动版本，自动安装对应后端的 `llama-bench`、准备虚拟环境并编译原生探针，完成后自动执行 `doctor` / `recommend` / `fit --preview` 自检（可选 `--profile` 微基准与 `--smoke` 本地模型冒烟）。
- **`recommend`**：按显存 / 内存划定硬件档位（4G / 6G / 8–12G / 16G / 20–24G / 32–48G / 64G+ 及各类 CPU 服务器），从内置预设（[benchmarks/model_presets.json](benchmarks/model_presets.json)）匹配主力模型、跨机锚点与推理参数。
- **`download` / `autopilot`**：支持 HTTP Range 断点续传、镜像自动回退（HF-Mirror / HuggingFace / ModelScope / 自定义源）、大小与 SHA-256 校验以及 GGUF 魔数检查，一键完成「识别 → 下载 → 实测 → 入榜」。

### 2. 模型适配与资源估算（`#fit`）

- 结合本机实时可用内存/显存、本地 GGUF 元数据与参考规格清单（[benchmarks/fit_catalog.json](benchmarks/fit_catalog.json)），在下载前即可估算模型权重与 KV 缓存占用并给出适配判断。
- 支持勾选多个本地模型同条件一键实测，先进行联合上下文验证再独立重复测速，记录输入/生成速度中位数与波动区间、内存与显存峰值（Windows PDH / Linux `nvidia-smi`）。
- 支持 `fit --config` 携带原配置换机复跑，以及 `diff --kind fit` 按模型 SHA-256 对齐两份适配报告。

### 3. 基准测试中心（`#benchmark` · E001–E007）与多实验对照

所有基准任务共享同一条串行执行队列，可在「任务队列（`#queue`）」实时查看进度、取消任务或打开报告，在「实验历史（`#history`）」按条件筛选、查看原始样本、一键按原配置复测。

| 编号 | 项目名称 | 适用范围 | 扫描 / 测量维度 | 核心指标与说明 |
|---|---|---|---|---|
| **E001** | CPU 线程扩展 | CPU | CPU 线程数 | 输入/生成速度中位数与范围、相对单线程加速比；保留 SQLite 索引、离线 HTML 与 CSV 报告 |
| **E002** | GPU 标准推理 | 单卡 GPU | 全层卸载 · 默认 5 次独立测量 | 默认 `pp512 / tg128`、`Batch/ubatch = 512`，报告中位数、波动、显存峰值、均功耗与 `Token/J`；缺采样不给标准成绩 |
| **E003** | GPU 卸载层数 | 混合推理 | `-ngl` 卸载层数（如 `0, 8, 16, 999`） | 实际分配层数、相对纯 CPU 加速比、显存峰值与 CPU/GPU 权重切分占比 |
| **E004** | Batch 扫描 | 单卡 GPU | 逻辑批大小（如 `32–512`） | 不同 Batch 对输入/生成吞吐的影响；微批留空时自动取 `min(batch, 512)` |
| **E005** | 上下文长度 | CPU / 单卡 GPU | 预填上下文深度（`-d`） | 预填指定长度后单独计时生成（默认 128 Token）；若 JSON 与日志无法证实预填深度则标为「未验证」 |
| **E006** | 多用户并发 | 服务部署 | 并发请求数 | 同目录调用 `llama-server` 在回环地址临时起服，按目标并发预热并多轮压测，输出总吞吐、人均速率、TTFT、ITL、P95 / P99 尾延迟 |
| **E007** | 多卡扩展 | 多卡 GPU | 参与显卡组合 | 多卡总吞吐、相对单卡加速比、扩展效率与逐卡显存/利用率/功耗分布 |

- **自定义负载**：E001、E002、E003、E004、E007 支持配置输入长度、输出长度、预填深度（输入与生成分开测量）、Batch、微批及 GPU KV 缓存精度（FP16 / Q8_0 / Q4_0）。
- **多实验对照**：在「实验历史」勾选两组及以上记录进入对照分析，可自由切换基线、通过柱状图与误差棒对比相对变化；扫描实验优先对齐共同有效档位，配置表默认高亮差异并在多变量同时变动时提示归因限制。
- **记录规范**：E002–E007 保存于 `results/gpu/GR-*`（支持导出本地实验 JSON）；E005 与未完成/失败尝试单独保存，不污染 GPU Roofline 分析。

### 4. 性能分析工作台（`#profiler`）

提供六大视图协同定位瓶颈，并支持导出离线 HTML / Markdown / JSON 报告：

- **总览对比（`#profiler/overview`）**：横向汇总 CPU 与 GPU 关键实测速度、带宽达成率与主要瓶颈结论。
- **内存占用（`#profiler/memory`）**：
  - **模型估算**：按本地 GGUF 解析单会话模型权重、KV 缓存（按 256 Token 对齐）与循环状态大小及占比，支持交互切换上下文长度与 FP16 / Q8_0 / Q4_0 KV 精度（估算不含计算缓冲区与运行时开销）。
  - **实验分配记录**：从已完成实验的 `llama.cpp` 日志提取按设备归类的模型、KV、循环状态、计算与输出缓冲区分配明细（与进程常驻内存 / 整卡显存峰值口径区分展示）。
- **CPU 分析（`#profiler/cpu`）**：原生 C++17 / OpenMP / AVX2 微基准（Read / Copy / Triad 带宽、8 KiB–128 MiB Cache 带宽与指针追踪延迟、FP32 FMA 算力），结合 GGUF 算术强度生成 **CPU Roofline**、理论上限达成率、Amdahl 并行效率及跨快照/跨实验回归对比。
- **GPU 分析（`#profiler/gpu`）**：独立子进程运行 CUDA / NVRTC / cuBLAS 微基准（显存带宽、缓存层级、FP32/TF32/FP16/BF16/INT8 算力、PCIe H2D/D2H/双向带宽），叠加 NVML 遥测数据，给出 **8 维度 GPU 瓶颈诊断**（显存带宽、GPU 算力、显存容量、PCIe 传输、并行度不足、CPU 供给、功耗限制、温度限制）与 **GPU Roofline**。
- **权重参考线**：CPU / GPU Roofline 均支持分别开关 FP32、FP16、Q8_0、Q4_0、Q3_K 权重参考线，展示按 GGML 块大小估算的单 Token 纯权重读取上限。
- **混合推理与多卡分析（`#profiler/hybrid` · `#profiler/multi`）**：自动识别最大安全卸载层数、显存/PCIe 带宽比、推荐卸载档位与多卡扩展效率。

### 5. 自动调优（`#optimizer`）

- 在同源多量化权重、CPU 线程数、GPU 卸载层数（`-ngl`）、Batch Size、KV Cache 精度（FP16 / Q8_0 / Q4_0）构成的联合空间中搜索最优配置，支持针对 `decode` / `prefill` / `balanced` 目标及内存/速度约束筛选。
- 支持 **贝叶斯高斯过程优化（Matérn GP + Expected Improvement）** 与确定性初筛策略；入围配置经 **ABBA 交替独立复测** 消除热降频顺序偏差后排名。
- 一键复制推荐的 `llama-server` / `llama-bench` 启动参数，并支持导出可复跑的 `suite.json`、CSV、HTML 与 Markdown 报告。

### 6. 公开数据库与排行榜（`#leaderboard`）

- 一键脱敏发布已完成的 `F-*`（模型适配）、`E001-*`（CPU 线程）、`T-*`（自动调优）与 `GR-*`（GPU 基准）结果，自动剥离本地绝对路径、主机名与用户名。
- 内置五大维度视图：**CPU 排行**、**GPU 排行**、**量化速度与精度帕累托图**、**推理框架 / 后端对比**、**硬件性价比（t/s per 千元，支持自定义硬件参考价）**。
- 支持导出/导入跨机器脱敏 JSON 分享包，以及通过 `INFERLAB_LEADERBOARD_URL` 推送至远端汇总服务。

### 7. 内置指标文档（`#docs`）

- 按「推理吞吐与延迟 / Roofline 与瓶颈 / 带宽、缓存与总线 / 算力、架构与量化 / 扩展、混合与能效 / 测试与调优方法」六类整理全部核心指标、计算公式与解读要点，可在各分析图表旁点击帮助图标直接跳转查阅。

## 命令行工具链（CLI）

Windows 使用 `.\inferlab.cmd`，Linux / macOS 使用 `./inferlab.sh`（均支持全局参数 `--bench <路径>`、`--output <目录>`、`--json`）：

```powershell
# 1. 硬件体检与自动推荐（Linux 首次部署请先运行 ./inferlab.sh bootstrap）
.\inferlab.cmd doctor
.\inferlab.cmd recommend

# 2. 下载模型与服务器一键自检
.\inferlab.cmd download
.\inferlab.cmd autopilot --include-smoke --publish

# 3. 模型适配估算与同条件实测
.\inferlab.cmd fit --preview --device Vulkan0
.\inferlab.cmd fit --models .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --device Vulkan0 --repeats 3

# 4. CPU 硬件微基准、E001 基准与 Roofline 报告
.\inferlab.cmd profile --mode full
.\inferlab.cmd bench --model .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --threads 1 2 4 8 --repeats 5
.\inferlab.cmd analyze --out profiler-report.html

# 5. GPU 硬件体检、CUDA 微基准、压测与瓶颈分析
.\inferlab.cmd gpu doctor
.\inferlab.cmd gpu probe --mode full
.\inferlab.cmd gpu run --kind standard --model .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf
.\inferlab.cmd gpu analyze --out gpu-report.html

# 6. 贝叶斯自动调优（GP + ABBA 复测）
.\inferlab.cmd tune --model .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --strategy bayesian --budget 8 --repeats 3 --export tune-report.html

# 7. 声明式实验流水线、历史复跑与跨机核对
.\inferlab.cmd suite .\benchmarks\default_suite.json
.\inferlab.cmd replay F-20261215-185540-611539
.\inferlab.cmd diff --kind fit F-20261215-185156-484489 F-20261216-101500-123456

# 8. 脱敏发布（支持 F- / E001- / T- / GR-）与排行榜导出/导入
.\inferlab.cmd publish F-20261215-185540-611539
.\inferlab.cmd leaderboard --view gpu
.\inferlab.cmd leaderboard --export my-machine-bench.json
.\inferlab.cmd leaderboard --import server-bench.json
```

## 环境变量

| 变量名 | 说明 |
|---|---|
| `INFERLAB_BENCH` | 手动指定 `llama-bench`（Windows 为 `llama-bench.exe`）可执行文件路径，优先级高于 `.tools/` 自动发现 |
| `INFERLAB_ALLOWED_HOSTS` | 远程访问模式下允许的额外域名列表（逗号分隔），等价于多次传入 `--allowed-host` |
| `INFERLAB_GITHUB_MIRROR` | `bootstrap` 下载 `llama.cpp` 时用于替换 `https://github.com` 的镜像前缀 |
| `INFERLAB_HF_ENDPOINT` | 模型下载自定义 HuggingFace 镜像地址（未设置时也会读取 `HF_ENDPOINT`） |
| `INFERLAB_LEADERBOARD_URL` | 排行榜远程汇总服务接口地址，配合 `publish --push` 或 Web 端远程推送使用 |
| `INFERLAB_TEST_NATIVE` | 设为 `1` 时在单元测试中额外编译并验证原生 C++ 硬件探针 |

## 项目结构

```text
InferLab/
├── backend/            # FastAPI 服务、CLI、硬件/GPU 采集、E001–E007 执行器、Roofline 分析、调优与排行榜
├── frontend/           # React 19 + TypeScript + ECharts Web 控制台及前端单测
├── core/               # 原生微基准探针源码（inferlab_probe.cpp / inferlab_gpu.cu）
├── benchmarks/         # 预设模型清单、适配参考规格、排行榜参考基准与示例 suite.json
├── experiments/        # 实验记录与脱敏实测报告（如 E001.md）
├── docs/               # 服务器适配规划、后端解耦与架构文档
├── tests/              # Python 单元与集成测试套件
├── Start-InferLab.cmd  # Windows 一键启动桌面 Web 控制台
├── start-server.sh     # Linux 启动 Web / API 服务
├── inferlab.cmd        # Windows CLI 入口
└── inferlab.sh         # Linux / macOS CLI 与 bootstrap 入口
```

## 开发与测试

**Windows（PowerShell）：**

```powershell
# 前端依赖安装、构建与测试
npm --prefix frontend ci
npm --prefix frontend run build
node --test "frontend/tests/*.test.mjs"

# 后端单元测试（设置 $env:INFERLAB_TEST_NATIVE="1" 可附带编译并测试原生 CPU 探针）
.\.venv\Scripts\python.exe -W ignore::DeprecationWarning -m unittest discover -s tests -v
```

**Linux / WSL：**

```bash
npm --prefix frontend ci
npm --prefix frontend run build
node --test "frontend/tests/*.test.mjs"

.venv/bin/python -m unittest discover -s tests -v
```

## 文档与路线图

- 服务器适配与一键部署：[docs/server-adaptation.md](docs/server-adaptation.md)
- 后端解耦与自研推理引擎（TinyInfer）路线：[docs/backend-strategy.md](docs/backend-strategy.md)（当前暂缓）
- 首轮 CPU 基准实测示例：[experiments/E001.md](experiments/E001.md)
- 早期方案与阶段计划：[InferLab.md](InferLab.md)、[TASK_PLAN.md](TASK_PLAN.md)
