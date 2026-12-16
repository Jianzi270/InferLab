# InferLab (LocalAI Bench)

本地 AI 性能实验、分析、自动调优与排行榜平台 —— 面向本地大模型的 CPU-Z + 3DMark + Roofline 性能分析工具链。

## 快速开始

- **Windows 桌面界面**：双击 [Start-InferLab.cmd](Start-InferLab.cmd)（默认 `http://127.0.0.1:8765/`），自动检测 CPU、GPU、内存、显存与 `llama-bench`（CPU / Vulkan / CUDA）。
- **新 Linux 服务器一键部署与自检**：

  ```bash
  # 1. 部署：Python 依赖、原生探针、固定版 llama.cpp（按驱动自动选 CPU / Vulkan / CUDA 12.8 / CUDA 13.5）
  ./inferlab.sh bootstrap

  # 2. 查看硬件档位与推荐模型 / 推理参数
  ./inferlab.sh recommend

  # 3. 一键下载推荐模型、完成实测并脱敏入榜（--include-smoke 附带 0.5B 跨机基准锚点）
  ./inferlab.sh autopilot --include-smoke --publish

  # 4. Web 控制台：默认只监听 127.0.0.1，推荐 SSH 隧道访问
  ./start-server.sh --port 8765
  # 本机执行：ssh -L 8765:127.0.0.1:8765 user@host
  ```

  `bootstrap` 固定 `llama.cpp` b12977 并校验 SHA-256，支持 `--dry-run`、`--offline --from <目录>`（含 `wheels/` 与 tar.gz 的离线包）和 `--github-mirror`。远程直连需同时加 `--host 0.0.0.0 --allow-remote`；远程模式**没有内置账号/鉴权**，请只在可信网络使用，域名访问需 `--allowed-host` 或 `INFERLAB_ALLOWED_HOSTS`（IP 地址始终允许）。完整流程、支持范围与待办见 [docs/server-adaptation.md](docs/server-adaptation.md)。

## 核心模块

1. **服务器自检 (`#autopilot`)**：
   - `bootstrap` 完成 Linux 环境部署：识别发行版 / 架构 / GPU / 驱动，自动选择并安装固定版 `llama-bench`（CPU、Vulkan、CUDA 12.8、CUDA 13.5），准备虚拟环境与原生探针，并跑 `doctor` / `recommend` / `fit --preview` 自检；可选用本地模型做一次 32/8 token 冒烟实测。
   - `recommend` 按显存 / 内存划定硬件档位（4G / 6G / 8–12G / 16G / 20–24G / 32–48G / 64G+ 及各类 CPU 服务器），从内置预设（[model_presets.json](benchmarks/model_presets.json)）匹配主力模型、基准锚点与推理参数。
   - `download` / `autopilot` 内置断点续传、镜像回退（HF-Mirror / HuggingFace / ModelScope / 自定义）、文件大小与 SHA-256 完整性校验及 GGUF 头检查，一键完成「识别 → 下载 → 实测 → 入榜」。
2. **模型适配 (`#fit`)**：
   - 自动读取本机 CPU、GPU 与可用内存/显存，结合本地 GGUF 与参考规格清单（[fit_catalog.json](benchmarks/fit_catalog.json)）估算权重与 KV 缓存占用。
   - 勾选本地模型一键同条件实测，记录联合上下文验证、输入/生成速度中位数与波动区间、内存/显存峰值（Windows PDH / Linux `nvidia-smi`）。支持 `fit --config` 按原配置换机复跑，以及 `diff --kind fit` 并排核对两份报告。
3. **基础跑分 (`#benchmark` · E001)**：
   - CPU 多线程扫描，SQLite 历史索引，离线可打印 HTML / CSV 报告。
4. **性能分析 (`#profiler` · Phase 2)**：
   - 原生 C++17 / OpenMP / AVX2 微基准探针（[inferlab_probe.cpp](core/inferlab_probe.cpp)），实测多核内存带宽（Read / Copy / Triad）、8 KiB–128 MiB Cache 层级带宽与指针追踪延迟、FP32 FMA 算力；Linux 下通过 sysfs 读取物理核与缓存层级。
   - 自动解析 GGUF 权重结构与算术强度，生成 **Roofline 性能模型**、理论上限 vs 实测达成率、Amdahl 并行效率、跨快照/跨实验回归对比，以及离线 HTML/Markdown 报告。
5. **自动调优 (`#optimizer` · Phase 3)**：
   - 跨权重（同源多量化）、线程数、GPU 卸载层数（`-ngl`）、Batch Size、KV Cache 精度（FP16 / Q8_0 / Q4_0）联合搜索。
   - 支持 **贝叶斯高斯过程优化（Matérn GP + Expected Improvement）** 与确定性覆盖初筛，入围配置经 ABBA 交替独立复测排名，一键复制 `llama-server` 推理参数并导出可复跑 `suite.json`。
6. **公开数据库与排行榜 (`#leaderboard` · Phase 4)**：
   - 一键脱敏发布任意已完成的 `F-*`、`E001-*` 或 `T-*` 实测结果（自动移除本地路径、主机名与用户名）。
   - 提供五大维度对比：**CPU 排行**、**GPU 排行**、**量化速度与精度帕累托图**、**推理框架 / 后端对比**、**硬件性价比（t/s per 千元，支持实时自定义硬件价格）**。
   - 支持导出/导入跨机器脱敏 JSON 分享包，以及通过环境变量 `INFERLAB_LEADERBOARD_URL` 推送至社区汇总服务。

## 可重复命令行工具链（CLI）

Windows 使用 `.\inferlab.cmd`，Linux/macOS 使用 `./inferlab.sh`（均支持全局参数 `--bench`、`--output`、`--json`）：

```powershell
# 1. 硬件体检与自动推荐（Linux 首次部署先运行 ./inferlab.sh bootstrap）
.\inferlab.cmd doctor
.\inferlab.cmd recommend

# 2. 下载模型并完成服务器自检（Linux 服务器也可用 ./inferlab.sh）
.\inferlab.cmd download
.\inferlab.cmd autopilot --include-smoke --publish

# 3. 模型适配估算与同条件实测
.\inferlab.cmd fit --preview --device Vulkan0
.\inferlab.cmd fit --models .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --device Vulkan0 --repeats 3

# 4. 硬件微基准 + Roofline 性能分析
.\inferlab.cmd profile --mode full
.\inferlab.cmd analyze --out profiler-report.html

# 5. 贝叶斯自动调优（GP + ABBA 复测）
.\inferlab.cmd tune --model .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --strategy bayesian --budget 8 --repeats 3 --export tune-report.html

# 6. 一键执行整套声明式实验流水线 / 复跑历史实验
.\inferlab.cmd suite .\benchmarks\default_suite.json
.\inferlab.cmd replay F-20261215-185540-611539

# 7. 跨机核对：同一模型、同一负载的两份适配报告
.\inferlab.cmd diff --kind fit F-20261215-185156-484489 F-20261216-101500-123456

# 8. 脱敏发布与排行榜查询 / 跨机合并
.\inferlab.cmd publish F-20261215-185540-611539
.\inferlab.cmd leaderboard --view gpu
.\inferlab.cmd leaderboard --export my-machine-bench.json
.\inferlab.cmd leaderboard --import server-bench.json
```

Linux 服务器额外可用 `./inferlab.sh bootstrap ...` 与 `./start-server.sh ...`；远程访问默认关闭，确需开启时同时传 `--host 0.0.0.0 --allow-remote`，并设置 `--allowed-host` / `INFERLAB_ALLOWED_HOSTS` 限制可访问的主机名。

## 规划

- 服务器适配与一键部署：[docs/server-adaptation.md](docs/server-adaptation.md)（M2–M4 已实现并在 WSL 验证；M5 真机验收待服务器租用）
- 后端解耦与 TinyInfer 路线：[docs/backend-strategy.md](docs/backend-strategy.md)（当前暂缓）

## 开发与测试

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -W ignore::DeprecationWarning -m unittest discover -s tests -v
```

Linux / WSL 上对应 `.venv/bin/python -m unittest discover -s tests -v`；依赖见 [requirements.txt](requirements.txt)（含测试用 `httpx`）。设置 `INFERLAB_TEST_NATIVE=1` 可额外编译并运行原生探针测试。

放入 CUDA / Vulkan 版 `llama-bench` 到 `.tools/<build>/` 或通过 `INFERLAB_BENCH` 指定路径即可解锁 GPU 卸载与调优；Linux 服务器直接运行 `./inferlab.sh bootstrap` 会自动安装。
