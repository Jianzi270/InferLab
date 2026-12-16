# 服务器适配与一键部署计划

- 状态：**M2–M4 已实现并在 WSL Ubuntu 24.04 验证**；M5 真机验收待服务器租用。
- 更新：2026-12-16
- 关联：[TASK_PLAN.md](../TASK_PLAN.md) 的「服务器适配」、[后端解耦与 TinyInfer 路线](backend-strategy.md)（TinyInfer 当前暂缓）

## 1. 目标与结论

目标：在一台新租的 Linux 服务器上，执行一条命令把 InferLab 从「只有仓库」带到「能测」，再沿用本机同一套测试配置完成实测、对比和发布。

**能做到吗：能，但「一键」有边界。**

| 可以自动完成 | 不能替你做（前置条件或需人工） |
|---|---|
| 识别发行版、架构、CPU、内存、磁盘、GPU、驱动、CUDA、Vulkan、Python、g++、权限 | GPU 驱动和内核模块（由云镜像或宿主机提供） |
| 安装用户态依赖：venv、Python 包、编译探针；缺 g++/python3-venv 且允许时用 apt/dnf 等安装 | 租用服务器、SSH 凭据、系统重装、安全策略 |
| 按 NVIDIA 驱动 / CUDA 版本或 Vulkan 自动选后端，下载官方固定版本 `llama-bench` b12977 并校验 SHA-256 | 访问 GitHub / HuggingFace（受限时用镜像或离线包） |
| 显式指定时下载模型：断点续传、镜像回退、大小与 SHA-256 校验 | 选择模型、确认许可与存储成本 |
| 自检：`doctor`、`recommend`、`fit --preview`，可选硬件微基准与 32/8 token 冒烟实测 | 非 Ubuntu 发行版、ARM64、ROCm 的完整自动适配（二等 / 手动） |
| 生成就绪报告和下一步命令 | 远程访问的账号鉴权（当前远程模式无内置鉴权，推荐 SSH 隧道） |

**判定标准**：Ubuntu 22.04 / 24.04 x64、NVIDIA 驱动已就绪（或纯 CPU）、能访问 GitHub 或镜像、有 sudo 的机器上，克隆仓库后执行 `./inferlab.sh bootstrap`，能到达「`doctor` 通过、`recommend` 就绪、`fit --preview` 可用」；提供一个本地模型并加 `--smoke` 时能完成一次实测。失败时明确列出缺什么、怎么补，不留下半装状态。

**后端策略**：长期目标是把测量后端换成自研 TinyInfer，该方向当前暂缓，先保持 llama.cpp。计划仍按「引擎可插拔」设计：`bootstrap` 与配置不绑定 `llama-bench`，后续接入其他引擎时不用重写业务代码。接口、耦合点和分步路线见 [后端解耦与 TinyInfer 路线](backend-strategy.md)。

`llama.cpp` b12977 官方已提供 Ubuntu x64 的 CPU、Vulkan、CUDA 12.8、CUDA 13.5（带 cudart 运行库包）、ROCm 10.0、OpenVINO、SYCL 包，以及 Ubuntu arm64 包。当前 `bootstrap` 只内置了 **x86_64 的 CPU / Vulkan / CUDA 12.8 / CUDA 13.5**；其他组合需手动放置 `llama-bench` 并设置 `INFERLAB_BENCH`。

## 2. 已实现（对应原 M2–M4）

### M2 Linux 运行基础

- **平台采集**：Linux CPU 型号读 `/proc/cpuinfo`；内存规格用 `dmidecode`（缺失/无权限时标未知）；GPU 优先 `nvidia-smi`，无结果时 `lspci` 回退；`gpu_hint` 按平台输出 Linux 文案。
- **原生探针**：C++ 探针新增 Linux sysfs 拓扑与缓存实例采集（物理核、逻辑线程、L1/L2/L3），Windows 分支输出不变。
- **部署脚本**：`./inferlab.sh bootstrap` 负责依赖、探针、`llama-bench` 与自检；`inferlab.sh` / `start-server.sh` 在首次运行时自动准备 Python 环境，缺少前端构建产物时自动降级为 API（`--headless`）模式。

### M3 跨机同配置（主要流程已具备）

- 模型身份：实测记录保存文件 SHA-256；推荐预设保存精确字节数与 SHA-256。
- 同配置复跑：`./inferlab.sh fit --config <本机 report.json> --models <服务器上的模型> --device <CUDA0 等>`。
- 报告核对：`./inferlab.sh diff --kind fit <本机 F-*> <服务器 F-*>`，按 SHA-256 对齐模型，输出输入/生成速度差值与内存/显存变化；负载（prompt/generation/repeats）不一致时会提示。
- 服务器独有测试：结果带机器标识（`machine_id`、OS、CPU、GPU、显存采集方式）；排行榜按硬件条目展示，不与笔记本结果混排；跨机分享用 `leaderboard --export/--import`。
- 基准锚点：`autopilot --include-smoke` 会附带 Qwen2.5-0.5B Q4_K_M 作为跨机核对锚点。

### M4 一键 bootstrap

- **后端选择**：`--backend auto` 按 `nvidia-smi` 报告的 CUDA 版本选择 CUDA 13.5 / 12.8；驱动过旧或纯 CPU 时退回 Vulkan / CPU。也可显式 `cpu`、`vulkan`、`cuda`、`cuda-12.8`、`cuda-13.5`。
- **固定版本与校验**：`llama.cpp` b12977 官方 tar.gz 固定大小与 SHA-256；解压前检查路径穿越与逃逸链接；解压后校验 `llama-bench --version`。
- **Python 环境**：优先复用已有 `.venv` 或系统依赖；缺少 `ensurepip` 时支持离线 pip wheel；联网时走 pip，离线时用 `wheels/`；缺 `python3-venv` / `g++` 且有 root/免密 sudo 时自动 `apt-get`/`dnf` 安装。
- **离线包**：`--offline --from DIR`，`DIR` 内含 `wheels/*.whl` 与对应的 llama.cpp tar.gz；`--github-mirror` 可替换 GitHub 前缀。
- **自检**：`doctor` → `recommend` → `fit --preview`（固定使用本次安装的 `llama-bench`）；可选 `--profile`（硬件微基准 quick）与 `--smoke --model <本地 GGUF>`；结果写入 `results/bootstrap/<host>-<时间>.json` 与 `latest.json`。
- **一键自检与下载**（与另一路并行实现合并）：`recommend`、`download`、`autopilot`；`model_presets.json` 11 个预设覆盖 0.5B 至 72B；下载支持 Range 续传、镜像回退、`Content-Range` 校验、目标大小 / SHA-256 / GGUF 头校验、同一模型并发下载互斥；自检完成后可脱敏发布排行榜。
- **远程访问**：默认只监听 `127.0.0.1`；绑定非回环地址必须显式加 `--allow-remote`，启动时打印无鉴权警告；Host/Origin 校验允许回环、IP 字面量与 `--allowed-host` / `INFERLAB_ALLOWED_HOSTS` 白名单中的域名（阻断 DNS rebinding）；POST 仍需 `X-InferLab: 1`。

## 3. 使用方式

```bash
# 首次部署（联网）
./inferlab.sh bootstrap
# 或离线：wheels/ + llama-b12977-bin-ubuntu-*.tar.gz 放在 DIR 中
./inferlab.sh bootstrap --offline --from /path/to/bundle
# 只看计划：./inferlab.sh bootstrap --dry-run
# 只准备 Python 依赖：./inferlab.sh bootstrap --deps-only

# 推荐与自检
./inferlab.sh recommend
./inferlab.sh autopilot --include-smoke --publish
./inferlab.sh doctor
./inferlab.sh fit --preview --models models/qwen2.5-0.5b-instruct-q4_k_m.gguf --device CUDA0

# Web 控制台（推荐 SSH 隧道）
./start-server.sh --port 8765
ssh -L 8765:127.0.0.1:8765 user@host

# 确需直接监听（无内置鉴权，仅可信网络；域名需 --allowed-host）
./start-server.sh --host 0.0.0.0 --allow-remote --allowed-host bench.example.com --port 8765
```

离线包目录示例：

```text
bundle/
├── wheels/                                  # pip、fastapi、uvicorn、psutil、numpy、pydantic、httpx 等 manylinux wheel
├── llama-b12977-bin-ubuntu-x64.tar.gz       # 或 vulkan / cuda-12.8（含 cudart）/ cuda-13.5
└── cudart-llama-b12977-bin-ubuntu-cuda-*.tar.gz
```

模型下载由 `download` / `autopilot` 负责；`bootstrap --model` 只接收**本地** GGUF（用于预览和冒烟），不在 bootstrap 阶段拉取远程模型。

## 4. 支持矩阵

| 环境 | 级别 | 说明 |
|---|---|---|
| Ubuntu 22.04 / 24.04 x64 + NVIDIA（驱动已装） | 一等 | `bootstrap` 自动选 CUDA 12.8 / 13.5（按驱动 CUDA 版本） |
| Ubuntu 22.04 / 24.04 x64，仅 CPU 或 Vulkan | 一等 | CPU / Vulkan 官方包；显式 `--backend vulkan` |
| Debian 12、RHEL 9、Rocky、Alma、Fedora x64 | 二等 | pip/venv 可走；系统包映射为 apt/dnf 尽力而为；Ubuntu 构建的 glibc 兼容性需实测 |
| 其他 glibc Linux、无 sudo | 二等 | 用户态 venv + 离线 `--from`；探针编译失败自动退回 NumPy |
| ARM64 | 手动 | `bootstrap` 未内置 arm64 清单；可下载官方 arm64 包并设置 `INFERLAB_BENCH` |
| AMD ROCm | 手动 | `llama-bench` 官方有 ROCm 包；依赖宿主 ROCm 运行时，当前未自动安装 |
| Windows 本机 | 已有 | 保持现状；`bootstrap` 仅面向 Linux，Windows 用 `Start-InferLab.cmd` |

## 5. 验证记录（2026-12-16，WSL Ubuntu 24.04 x64）

WSL 环境没有外网和免密 sudo，因此离线包路径被完整验证；CUDA 通过 WSL 的 nvidia-smi（RTX 3060 Laptop，驱动 581.42 / CUDA 13.0）验证。

- **测试**：Windows 172 项通过（1 跳过）；WSL 172 项通过（2 跳过）。
- **CPU 路径**：`bootstrap --offline --from <bundle> --backend cpu --smoke` → 安装 CPU 版 b12977、探针、venv；`doctor` 显示 8C/16T、AVX2、NVIDIA 6 GiB；Qwen2.5-0.5B Q4_K_M 冒烟：prefill 约 142–157 t/s、decode 约 57–58 t/s（8 线程）。
- **CUDA 路径**：`bootstrap --offline --from <bundle> --backend auto --smoke` → 自动选 `cuda-12.8`（驱动 CUDA 13.0），合并 cudart，`doctor` 显示 `CUDA0` 与 GPU Offload 已就绪；同一模型冒烟：prefill 约 1432–1716 t/s、decode 约 205–232 t/s（CUDA0）。
- **autopilot**：本地 0.5B、`--no-download --publish` 在 CUDA0 完成实测（decode 约 288–304 t/s）并成功发布排行榜条目；`--include-smoke` 用于跨机锚点。
- **Web / 远程校验**：`start-server.sh --port 8899` 启动成功；`/api/health` 正常；`/api/server/recommend?device=cpu` 返回推荐；伪造非回环 `Host` 返回 403。
- **探针**：WSL `--info` 物理核 8、逻辑线程 16，L1d/L1i/L2/L3 实例数与 `lscpu` 一致；Windows 输出保持不变。

## 6. 尚未完成（等服务器）与已知限制

**M5 真机验收（等服务器租用后）**：

- 在真实 Ubuntu + NVIDIA 服务器上跑 `bootstrap`（联网 + 镜像），确认驱动/CUDA 选择、cudart 运行库、`doctor` 设备列表与显存采集（`nvidia-smi` 进程显存峰值）。
- 同一模型同负载核对：笔记本 F-* 报告 vs 服务器报告（`diff --kind fit`），记录差异与原因。
- 测笔记本放不下的模型（按显存选 14B / 32B / 70B），覆盖资源不足、超时、缺后端等失败场景。
- 服务器独有测试与排行榜：`autopilot --publish`、`leaderboard --export/--import`、跨机合并。
- 在目标网络复核 HF-Mirror / ModelScope 可达性；若需要，补全各预设的 ModelScope 源。

**已知限制（本轮未做）**：

- **远程无鉴权**：`--allow-remote` 只做 Host/Origin/CSRF 白名单校验，没有账号/Token；必须只在可信网络使用，优先 SSH 隧道。远程模式仍可触发下载、实测与发布。
- **非 x86_64 / 非 NVIDIA 自动安装**：ARM64、ROCm、OpenVINO、SYCL 未纳入 `bootstrap` 清单，需手动放置并设置 `INFERLAB_BENCH`。
- **模型源覆盖**：仅 0.5B / 1.5B 配了 ModelScope 回退；其余预设走 HF-Mirror / HuggingFace。`hf-mirror` 当前可能 308 跳转至官方 HF，下载器已能跟随 308 并记录实际镜像。
- **取消与单实例**：硬件微基准阶段不可立即取消；CLI 与 Web 同时运行自检/下载时没有跨进程单实例锁（进程内已串行、下载有文件锁与互斥）。
- **bootstrap 下载**：llama.cpp 包下载无断点续传（有大小与 SHA-256 校验）；模型下载有续传。
- **前端无自动化测试**；`bootstrap` 在 Windows 不支持（用 `Start-InferLab.cmd`）。
- 空文件 `agent.md` 与本项目无关，未跟踪、未改动。

## 7. 待确认

- 服务器规格、系统、GPU、驱动/CUDA 版本，以及是否允许 SSH。
- 是否接受 Docker 兜底方案。
- 首轮要测的模型清单（7B / 14B / 32B / 70B）以及模型来源与 GitHub / HuggingFace 可达性。
