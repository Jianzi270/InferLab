# InferLab (LocalAI Bench)

本地 AI 性能实验、分析、自动调优与排行榜平台 —— 面向本地大模型的 CPU-Z + 3DMark + Roofline 性能分析工具链。

## 快速开始

- **Windows 桌面界面**：双击 [Start-InferLab.cmd](Start-InferLab.cmd)（默认 `http://127.0.0.1:8765/`），自动检测 CPU、GPU、内存、显存与 `llama-bench`（CPU / Vulkan / CUDA）。
- **Linux / 无桌面服务器**：使用 `./inferlab.sh` 执行命令行工具链，或运行 `python3 -m backend.server --port 8765`。一键适配不同服务器的支持范围与步骤见 [docs/server-adaptation.md](docs/server-adaptation.md)。

## 核心模块

1. **模型适配 (`#fit`)**：
   - 自动读取本机 CPU、GPU 与可用内存/显存，结合本地 GGUF 与参考规格清单（[fit_catalog.json](benchmarks/fit_catalog.json)）估算权重与 KV 缓存占用。
   - 勾选本地模型一键同条件实测，记录联合上下文验证、输入/生成速度中位数与波动区间、内存/显存峰值（Windows PDH / Linux `nvidia-smi`）。
2. **基础跑分 (`#benchmark` · E001)**：
   - CPU 多线程扫描，SQLite 历史索引，离线可打印 HTML / CSV 报告。
3. **性能分析 (`#profiler` · Phase 2)**：
   - 原生 C++17 / OpenMP / AVX2 微基准探针（[inferlab_probe.cpp](core/inferlab_probe.cpp)），实测多核内存带宽（Read / Copy / Triad）、8 KiB–128 MiB Cache 层级带宽与指针追踪延迟、FP32 FMA 算力。
   - 自动解析 GGUF 权重结构与算术强度，生成 **Roofline 性能模型**、理论上限 vs 实测达成率、Amdahl 并行效率、跨快照/跨实验回归对比，以及离线 HTML/Markdown 报告。
4. **自动调优 (`#optimizer` · Phase 3)**：
   - 跨权重（同源多量化）、线程数、GPU 卸载层数（`-ngl`）、Batch Size、KV Cache 精度（FP16 / Q8_0 / Q4_0）联合搜索。
   - 支持 **贝叶斯高斯过程优化（Matérn GP + Expected Improvement）** 与确定性覆盖初筛，入围配置经 ABBA 交替独立复测排名，一键复制 `llama-server` 推理参数并导出可复跑 `suite.json`。
5. **公开数据库与排行榜 (`#leaderboard` · Phase 4)**：
   - 一键脱敏发布任意已完成的 `F-*`、`E001-*` 或 `T-*` 实测结果（自动移除本地路径、主机名与用户名）。
   - 提供五大维度对比：**CPU 排行**、**GPU 排行**、**量化速度与精度帕累托图**、**推理框架 / 后端对比**、**硬件性价比（t/s per 千元，支持实时自定义硬件价格）**。
   - 支持导出/导入跨机器脱敏 JSON 分享包，以及通过环境变量 `INFERLAB_LEADERBOARD_URL` 推送至社区汇总服务。

## 可重复命令行工具链（CLI）

Windows 使用 `.\inferlab.cmd`，Linux/macOS 使用 `./inferlab.sh`（均支持全局参数 `--bench`、`--output`、`--json`）：

```powershell
# 1. 硬件与后端体检
.\inferlab.cmd doctor

# 2. 模型适配估算与同条件实测
.\inferlab.cmd fit --preview --device Vulkan0
.\inferlab.cmd fit --models .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --device Vulkan0 --repeats 3

# 3. 硬件微基准 + Roofline 性能分析
.\inferlab.cmd profile --mode full
.\inferlab.cmd analyze --out profiler-report.html

# 4. 贝叶斯自动调优（GP + ABBA 复测）
.\inferlab.cmd tune --model .\models\qwen2.5-0.5b-instruct-q4_k_m.gguf --strategy bayesian --budget 8 --repeats 3 --export tune-report.html

# 5. 一键执行整套声明式实验流水线 / 复跑历史实验
.\inferlab.cmd suite .\benchmarks\default_suite.json
.\inferlab.cmd replay F-20261215-185540-611539

# 6. 脱敏发布与排行榜查询 / 跨机合并
.\inferlab.cmd publish F-20261215-185540-611539
.\inferlab.cmd leaderboard --view gpu
.\inferlab.cmd leaderboard --export my-machine-bench.json
.\inferlab.cmd leaderboard --import server-bench.json
```

## 规划

- 服务器适配与一键部署：[docs/server-adaptation.md](docs/server-adaptation.md)
- 后端解耦与 TinyInfer 路线：[docs/backend-strategy.md](docs/backend-strategy.md)

## 开发与测试

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe -W ignore::DeprecationWarning -m unittest discover -s tests -v
```

放入 CUDA / Vulkan 版 `llama-bench` 到 `.tools/<build>/` 或通过 `INFERLAB_BENCH` 指定路径即可解锁 GPU 卸载与调优。
