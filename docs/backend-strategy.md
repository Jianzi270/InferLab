# 后端解耦与 TinyInfer 路线

- 状态：草案，2026-12-16；**暂缓**（同日决定先完成服务器适配，本文保留供后续启用）
- 目标：最终把测量后端从 llama.cpp 换成自研 TinyInfer；现阶段继续用 llama.cpp 作为参考实现。
- 关联：[InferLab.md](../InferLab.md) 第 5–6 节、[TASK_PLAN.md](../TASK_PLAN.md)、[服务器适配与一键部署计划](server-adaptation.md)

## 1. 结论

要做，但不要一次性重写：先把 llama.cpp 收进一层引擎适配器，再让 TinyInfer 作为第二个引擎接入，最后再切换默认引擎。现阶段 llama.cpp 仍是唯一能产出数据的后端，继续用它积累基线；TinyInfer 只有在同条件对比中站住，才替换它。

「解耦」的验收标准：

1. 测速、模型适配、自动调优、排行榜不再直接调用 `llama-bench`，也不依赖它的 JSON 字段和命令行参数。
2. 测试配置、结果记录、界面不把 llama.cpp 的参数当成通用字段。
3. llama.cpp 可以保留为参考实现和正确性对照，但不再是唯一能跑的后端。
4. 切换默认后端只需改配置，不改业务代码。

## 2. 现在耦合在哪

| 位置 | 耦合内容 | 处理方向 |
|---|---|---|
| `backend/bench.py` | llama-bench 必需参数（`-m -ngl -t -p -n -b -r -o json`）与 JSON 解析 | 移入 llama.cpp 适配器 |
| `backend/e001.py` | 组装 llama-bench 命令、按 `samples_ts` / `samples_ns` 解析样本 | 通过引擎接口执行 |
| `backend/fit_measure.py` | `-ngl -b -ctk -ctv -fa -dev` 参数、结果校验、联合上下文验证、显存采样 | 引擎负责 prepare / parse；联合验证统一封装 |
| `backend/trials.py`、`backend/optimizer.py` | 搜索维度固定为 threads / batches / gpu_layers / caches；检查必需 flags；推荐 `llama-server` / `llama-bench` 命令 | 引擎声明可用维度与推荐，搜索器只认维度名和值 |
| `backend/capabilities.py` | 查找 `.tools/*/llama-bench`，解析 `--list-devices`、`--help`、`load_backend:`、CPU DLL 名 | 移入 llama.cpp 引擎；`doctor` 列出所有可用引擎 |
| `backend/gguf.py` | GGUF 解析。GGUF 是模型格式，不是 llama.cpp 二进制 | 保留为公共模型层；TinyInfer 读取 GGUF 时复用规范与测试样本 |
| `backend/profiler.py` | Roofline 分析读取 E001 结果和 llama.cpp 元数据（构建号、CPU DLL） | 硬件微基准保持独立；实验分析改读通用结果，llama.cpp 专属展示归入引擎详情 |
| `backend/leaderboard.py` | 本地提取固定 `framework="llama.cpp"`；量化精度参考表来自 llama.cpp | 使用记录中的引擎名；精度参考表标明来源，TinyInfer 没有实测质量数据前不混用 |
| 前端 | 选项直接写 ngl、KV 缓存类型、设备名 | 由引擎能力决定显示哪些选项；llama.cpp 参数名不进入通用 schema |

## 3. 目标结构

建议新增 `backend/engines/`（Python 包名已经是 `backend`，适配器不要再叫 backend）：

- `base.py`：引擎协议与公共数据结构
- `llamacpp.py`：包装 `llama-bench`
- `tinyinfer.py`：调用自研 `tinyinfer` 可执行文件

接口草案：

```text
probe(root) -> Capabilities        # 是否可用、版本、设备、选项、限制
validate_model(path) -> ModelInfo  # 可接受的模型格式和参数上限
prepare(spec) -> RunPlan           # 要执行的命令或内置调用、预期输出
parse(raw, plan) -> Measurement    # 归一化结果
dimensions(request) -> list        # 可搜索维度（线程、批大小、GPU 层数、KV 精度、SIMD 路径等）
recommend(record) -> dict          # 复测命令、服务参数（可选，引擎专属）
```

统一测量结果包含：

- `samples`：prefill / decode 每秒 token 数、token 数；
- `resources`：RSS、显存峰值及采集方式；
- `verification`：联合上下文验证通过，或标注「该长度未验证」；
- `engine`：名称、版本、构建、实际参数；
- `model`：路径、大小、SHA-256。

约定：

- 现有 E001、F-*、T-* 记录保持可读；缺引擎字段的旧记录按 llama.cpp 处理，不做数据迁移。
- TinyInfer 不模仿 llama-bench 的 JSON；适配器负责把它的输出转成统一结果。
- TinyInfer 仍做成独立命令行程序（输出 JSON），由 InferLab 作为子进程启动。这样原始日志、取消、超时、RSS / 显存采样都能复用现有机制，也方便单独复测。

## 4. TinyInfer 路线

定位：先做「能正确跑通并测速的 C++ / OpenMP / SIMD 推理引擎」，不先做量化工具、训练、服务化。

窄起步建议：

- 模型：Qwen2 系列，先用本机的 Qwen2.5-0.5B-Instruct（`models/` 里已有 Q4_K_M、Q5_K_M）。
- 量化：FP16 参考路径 → Q8_0 → Q4_K_M / Q5_K_M；K-quant 先保证反量化正确。
- 硬件：x86-64 CPU + OpenMP + AVX2 先做；ARM、GPU 以后。
- 负载：单请求，固定 pp512 / tg128，与现有 E001、模型适配口径一致；KV Cache 先 F16。
- 先不做：批量并发、多卡、训练、全模型家族、GPU 内核、复杂采样（正确性阶段只用贪心）。

里程碑：

### TI-0 数值与算子正确性

- 读取 GGUF 元数据与张量（可参考 [gguf.py](../backend/gguf.py) 的字段定义），实现 FP32 / FP16 参考前向。
- 先以固定 token 序列绕过分词器，再补分词器。
- 单算子（RMSNorm、RoPE、SwiGLU、GQA attention、矩阵向量乘）对照参考实现；逐层与端到端 logits 设误差阈值。
- 验收：固定输入下，与独立参考实现（NumPy 或 llama.cpp）的贪心生成在约定 token 数内一致；测试可重复。

### TI-1 端到端跑通与量化算子

- 实现 Qwen2 前向、KV Cache、分词器，能读取本机 Q4_K_M / Q5_K_M 并生成文本。
- 与 llama.cpp 同模型、同提示、同参数（贪心）对比生成结果，记录差异与容差。
- 验收：固定提示能生成合理续写；与 llama.cpp 的贪心 token 对比写入测试；原始输出和日志保存。

### TI-2 性能与 SIMD

- Q4_K / Q5_K 反量化与点积 SIMD（AVX2）、OpenMP 线程、缓存分块；用 InferLab 的 Roofline 和 profiler 数据解释瓶颈（内存带宽还是算力）。
- 验收：pp512 / tg128 与 llama.cpp 同机同负载的对比数据齐全；差距有分析。先不设硬性的百分比目标。

### TI-3 接入 InferLab

- 增加 `tinyinfer` 引擎适配器；`bench`、`fit`、`tune` 可选择后端；排行榜可标记 `tinyinfer`；报告记录引擎名、版本、参数。
- 验收：同一配置在 llama.cpp 与 TinyInfer 上都能跑，结果并排对比；切换默认后端不改业务代码。

### TI-4 之后

- 更多模型架构 / 量化精度、KV Cache 量化、长上下文、GPU 后端；默认引擎切换到 TinyInfer，llama.cpp 保留为参考。

## 5. 与服务器适配的关系

- [服务器适配计划](server-adaptation.md) 的一键部署按「引擎可插拔」设计：`bootstrap` 负责安装或构建引擎；llama.cpp 作为参考包先跑通，TinyInfer 从源码构建（只需要编译器和模型）。
- 机器配置与测试配置不写死 llama.cpp 参数；`--backend auto` 选择可用引擎；服务器上可以同时装两套做同条件对比。
- TinyInfer 源码在仓库里，跨服务器构建比下载 llama.cpp 发行包更可控，但需要编译器、CMake（如使用）和 SIMD 兼容性验证。
- 服务器适配计划先不推翻，只把「引擎」列为一级概念，避免一键脚本和记录格式继续绑定 llama-bench。

## 6. 建议顺序与待确认

建议顺序：

1. 确认本文件后，把「后端协议 + llama.cpp 适配器」作为独立里程碑（先不改变现有行为，用现有测试保护）。
2. 服务器适配按计划推进 Linux 基础与一键部署，配置和记录从一开始带引擎字段。
3. TinyInfer 从 TI-0 开始独立推进，通过后再接入 InferLab。

待确认：

- TinyInfer 首版是否直接读 GGUF？还是先转成自有格式？
- 首版支持哪些模型家族与量化？是否只做 Qwen2 + Q4_K_M / Q5_K_M？
- 先做 CPU，还是必须带 GPU？
- llama.cpp 是否一直保留为默认后端，直到 TinyInfer 在约定负载上达标？达标标准怎么定？
- 分词器是否自研 BPE，还是先允许外部 tokenize？

## 7. 暂缓说明

2026-12-16：当前优先服务器适配，TinyInfer 方向暂缓。上面的待确认问题留到重启该方向时再回答；现有代码与后续排期不做与 TinyInfer 相关的改动。
