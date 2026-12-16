# 服务器适配与一键部署计划

- 状态：草案，2026-12-16
- 关联：[TASK_PLAN.md](../TASK_PLAN.md) 的「服务器适配」、[InferLab.md](../InferLab.md) 第 5–6 节
- 前提：服务器尚未租用。本文先定范围、方案和验收标准；拿到服务器配置后再做实机验收。

## 1. 目标与结论

目标：在一台新租的 Linux 服务器上，执行一条命令，把 InferLab 从「只有仓库」带到「能测」：识别硬件、装依赖、选后端、取固定版本 `llama-bench`、编译探针、可选拉取模型、自检；之后沿用本机同一套测试配置完成实测、对比和发布。

**能做到吗：能，但要把「一键」的边界说清楚。**

| 可以自动完成 | 不能替你做（前置条件或需人工） |
|---|---|
| 识别发行版、架构、glibc、CPU、内存、磁盘、GPU、驱动、Python、g++、权限、网络 | GPU 驱动和内核模块（由云镜像或宿主机提供） |
| 用 apt / dnf / pacman 安装缺失的用户态依赖（需要 root 或 sudo） | 租用服务器、SSH 凭据、系统重装、安全策略 |
| 按 GPU 与驱动选择后端，下载官方固定版本 `llama-bench` 并校验 SHA-256 | 访问 GitHub / HuggingFace（受限时需你提供镜像或离线包） |
| 编译或启用原生 C++ 探针（g++ / clang++，失败时退回 NumPy） | 选择模型、确认许可与存储成本 |
| 在显式指定时下载模型，校验大小与 SHA-256，检查磁盘余量 | 非 Ubuntu 发行版的全部差异（二等支持，尽力而为） |
| 运行 `doctor`、`profile`、`fit --preview` 与可选冒烟测试，生成机器档案 | 主动 SSH 到你的服务器（命令在服务器上执行） |

**「一键」的判定标准**：Ubuntu 22.04 / 24.04 x64、NVIDIA 驱动已就绪、能访问 GitHub 或镜像、有 sudo 的机器上，克隆仓库后执行一次 `./inferlab.sh bootstrap`，能到达「`doctor` 通过、`profile` 出数据、`fit --preview` 可用」；失败时明确列出缺什么、怎么补，不留下半装状态。

**后端策略**：长期目标是把测量后端从 llama.cpp 换成自研 TinyInfer，现阶段 llama.cpp 仍作为参考实现。这份计划按「引擎可插拔」设计：`bootstrap` 与配置不绑定 `llama-bench`，llama.cpp 先作为参考包安装，TinyInfer 就绪后从源码构建。接口、耦合点和分步路线见 [后端解耦与 TinyInfer 路线](backend-strategy.md)。

`llama.cpp` b12977 的官方发布包已覆盖 Ubuntu x64 的 CPU、Vulkan、CUDA 12.8、CUDA 13.5（含单独的 cudart 运行库包）、ROCm 10.0、OpenVINO、SYCL，以及 Ubuntu arm64 的 CPU、Vulkan、CUDA 13。CUDA 一键部署有现成二进制可用，不需要在服务器上源码编译（驱动仍由宿主提供）。其他发行版能否直接用这些包要以实测为准；不行时回退到 Vulkan / CPU，或源码编译。

## 2. 支持矩阵

| 环境 | 级别 | 说明 |
|---|---|---|
| Ubuntu 22.04 / 24.04 x64 + NVIDIA（驱动已装） | 一等 | 按驱动能力选 CUDA 12.8 / 13.5；失败回退 Vulkan / CPU |
| Ubuntu 22.04 / 24.04 x64，仅 CPU | 一等 | 官方 CPU 包 |
| Ubuntu 22.04 / 24.04 x64 + AMD | 二等 | 官方 ROCm 10.0 包，依赖宿主已装 ROCm 运行时；否则 Vulkan / CPU |
| Debian 12、RHEL 9、Rocky、Alma、Fedora x64 | 二等 | 适配 apt / dnf；Ubuntu 构建的 glibc 兼容性需实测，不行则源码编译或 Vulkan / CPU |
| 其他 glibc Linux、无 sudo | 二等 / 三等 | 用户态安装：venv + 手动放二进制；探针可退回 NumPy；给出明确手动步骤 |
| Ubuntu arm64 | 二等 | 有官方 CPU / Vulkan / CUDA 13 包；探针编译需实测 |
| Docker / 容器 | 三等（兜底） | 提供镜像；仍需 `--gpus all` 与 NVIDIA Container Toolkit；暂不优先 |
| Windows 本机 | 已有 | 保持现状 |

## 3. 一键流程

命令形态（草案，最终以实现为准）：

```bash
./inferlab.sh bootstrap --dry-run                    # 只打印将要做什么
./inferlab.sh bootstrap                              # 默认 auto：装到能跑
./inferlab.sh bootstrap --backend cuda               # 强制后端
./inferlab.sh bootstrap --model <url | hf:仓库:文件>  # 可选，显式指定时才下载
./inferlab.sh bootstrap --offline --from ./bundle    # 离线 / 内网包
./inferlab.sh doctor --json                          # 机器档案
```

约定：

- 固定 `llama.cpp` 版本（默认 b12977），换版本用 `--llama-version`；下载后校验 SHA-256。
- 镜像与代理用 `--github-mirror`、`--hf-endpoint` 或环境变量，不写死在代码里。
- 默认非交互，适合脚本；会改动系统包的操作只在缺依赖且允许时执行，先打印计划；`--dry-run` 不落盘。
- 模型下载默认关闭，只有显式传入地址才执行；不自动挑选模型。

执行步骤：

1. **探测**：OS、架构、glibc、CPU、内存、磁盘、GPU、驱动、CUDA、权限、Python、g++、网络、已有安装。
2. **生成计划**：后端、缺失依赖、待下载文件（大小 / SHA-256）、模型、写入路径。`--dry-run` 停在这里。
3. **安装**：优先用户态（venv + pip）；仅缺 Python venv 或 g++ 且允许时才用系统包管理器。参考引擎 llama.cpp 解压到 `.tools/<版本-后端>/`，探针编译到 `core/bin/`；TinyInfer 接入后改为从仓库源码构建。
4. **模型（可选）**：下到 `models/`，校验大小与 SHA-256，检查磁盘余量；已存在且哈希正确则跳过。
5. **配置**：写机器级配置（模型目录、后端、输出目录、镜像），不写死路径，不覆盖已有配置。
6. **自检**：`doctor` → `profile --mode quick` → `fit --preview` → 可选 0.5B 冒烟测试（提供模型时）。
7. **就绪报告**：机器摘要、选中后端、`llama.cpp` 版本与哈希、探针方式、下一步命令、Web 访问方式；写入 `results/bootstrap/<机器>/report.json`。失败时给出缺项和修复命令。

Web 访问：服务器默认只监听 `127.0.0.1`；推荐先建立 SSH 隧道再打开本地浏览器：

```bash
ssh -L 8765:127.0.0.1:8765 user@server
# 本地打开 http://127.0.0.1:8765/
```

不默认开放公网监听。

## 4. 跨机同配置与服务器独有测试

- **便携测试配置**：模型身份（文件名、大小、SHA-256）+ 负载（输入/生成长度、线程、重复次数、设备）+ 后端版本。本机导出，服务器导入；`replay` 前先校验模型哈希，不一致先提示。
- **机器档案**：记录 CPU、内存、GPU、显存、OS、驱动/CUDA、后端版本、显存采集方式（Windows PDH / Linux nvidia-smi）、机器角色（笔记本 / 服务器）和 `machine_id`。现有适配记录已有 `machine_id`，扩展到 E001 与 suite。
- **报告核对**：同模型同负载两份报告并排比较（吞吐、波动、内存/显存、联合验证状态）；差异明显时提示可能原因（设备、后端、电源策略、后台负载）。
- **服务器独有测试单独展示**：结果带机器标识，可按机器筛选；服务器上跑到的大模型不与笔记本结果混排，除非显式选择对比。
- **缺失值**：没有独立显存时显示「未采集 / 不适用」，不写 0。

## 5. 当前缺口（对应现有代码）

- `backend/hardware.py`：Linux CPU 型号用 `platform.processor()` 不可靠，应读 `/proc/cpuinfo` 或 `lscpu`；内存规格/理论带宽只有 Windows CIM 实现；GPU 只认 `nvidia-smi`，AMD / Intel 未识别。
- `backend/capabilities.py`：`gpu_hint` 文案仍是 Windows `.exe`；Linux 版 CUDA / Vulkan 探测未实测。
- 部署：没有 Linux 引导 / 安装脚本，`inferlab.sh` 只调用 CLI；README 只有一句 Linux 说明；没有固定版本与哈希清单。
- 配置：模型、`llama-bench`、输出目录以仓库相对路径为主；`INFERLAB_BENCH` 等环境变量零散，缺统一说明。
- 跨机：`suite` / `replay` 按路径找模型，不校验哈希；E001 / suite 记录缺 GPU 与机器角色字段；没有报告并排对比入口。
- Web：只监听回环地址；缺 SSH 隧道 / 服务器访问说明；没有按机器筛选的视图。
- 验证：Linux 路径尚未实测；WSL Ubuntu 24.04 已有 g++ 13 与 Python 3.12，缺 pip（可用 apt 补）。
- 工程：仓库根目录的 `agent.md` 是空文件且未跟踪，待确认删除或忽略。

## 6. 里程碑与验收

### M1 基线（已完成）

- Phase 1–4 实现与 CLI 提交为基线（`12b322e`）；本计划文档。

### M2 Linux 运行基础（不依赖服务器，WSL 验证）

- Linux 硬件采集补全；`gpu_hint` 按平台输出；部署脚本或 `bootstrap` 的探测 / 安装部分；README 服务器章节。
- 验收：WSL Ubuntu 24.04 中 `./inferlab.sh doctor`、`profile --mode quick`、`fit --preview`、CPU `bench` 可跑；测试全过；覆盖无 `nvidia-smi`、无 g++、无内存规格等降级路径。

### M3 跨机同配置

- 便携测试配置导出 / 导入与模型哈希校验；机器档案与角色；报告并排对比；按机器筛选。
- 验收：本机与 WSL 用同一份 Qwen2.5-0.5B Q4_K_M 配置各跑一遍，报告字段齐全且可对比。

### M4 一键 bootstrap（一等支持）

- `inferlab bootstrap`：探测 → 计划 → 安装 → 模型（可选）→ 自检 → 就绪报告；支持 `--dry-run`、`--json`、`--offline`、镜像；固定版本 + 哈希；可重复执行。
- 验收：干净 Ubuntu 22.04 / 24.04 上从克隆到 `doctor` 通过、`profile` 出结果；失败场景给出明确缺项与修复命令。

### M5 真机验收（拿到服务器后）

- 按 [TASK_PLAN.md](../TASK_PLAN.md)「服务器适配」执行：部署、GPU 后端、显存采集、同配置核对、笔记本放不下的大模型（按显存选 14B / 32B / 70B）、失败场景（资源不足、超时、缺后端）、服务器独有测试展示、排行榜发布 / 导入，更新验收表与实验记录。
- 验收：文档可让别人照做复现；报告记录机器标识、模型文件标识、后端版本及实际参数。

## 7. 风险与不做

- 驱动、内核、CUDA 宿主支持无法替用户安装；缺 `nvidia-smi` 时明确报缺并给出回退选项。
- 官方 Linux 包面向 Ubuntu / glibc，其他发行版需实测；不承诺「所有 Linux 一键」。
- GitHub / HuggingFace 受限时使用镜像或离线包，但需要你提供可达源。
- 不自动挑选或下载未授权模型，不自动开公网监听，不自动买服务器，不默认 SSH 到远程。
- 本轮不做：多卡 / 张量并行、并发压测、模型质量评测、Windows 服务器、K8s 调度。

## 8. 待确认

- 服务器规格、系统、GPU、驱动/CUDA 版本，以及是否允许 SSH。
- 是否接受 Docker 兜底方案。
- 首轮要测的模型清单（7B / 14B / 32B / 70B）以及模型来源与 GitHub / HuggingFace 可达性。
- 后端切换节奏：llama.cpp 与 TinyInfer 是否要同时装在一台服务器上做同条件对比；`--backend auto` 的默认选择规则。
