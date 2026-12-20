import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, BookOpen, Compass, HelpCircle, Search, X } from 'lucide-react'
import './metric-docs.css'

export type MetricCategory = 'throughput' | 'roofline' | 'memory' | 'compute' | 'scaling' | 'methodology'
export type MetricScope = '通用' | 'CPU' | 'GPU' | '混合'

export type MetricDoc = {
  id: string
  term: string
  en: string
  category: MetricCategory
  scope: MetricScope
  summary: string
  formula: string
  howToRead: string
  linkLabel: string
  linkHref: string
}

export const METRIC_CATEGORIES: { key: MetricCategory | 'all'; label: string }[] = [
  { key: 'all', label: '全部指标' },
  { key: 'throughput', label: '推理吞吐与延迟' },
  { key: 'roofline', label: 'Roofline 与瓶颈' },
  { key: 'memory', label: '带宽、缓存与总线' },
  { key: 'compute', label: '算力、架构与量化' },
  { key: 'scaling', label: '扩展、混合与能效' },
  { key: 'methodology', label: '测试与调优方法' },
]

export const METRIC_DOCS: MetricDoc[] = [
  // 1. Throughput & Latency
  {
    id: 'decode',
    term: '文本生成速度 (Decode)',
    en: 'tokens/s · tg128',
    category: 'throughput',
    scope: '通用',
    summary: '模型逐字吐出回答的速率，直接决定你肉眼看到打字流畅度。',
    formula: 'Decode (t/s) = 生成 Token 总数 ÷ 生成阶段耗时（秒）',
    howToRead: '日常阅读 ≥ 15 t/s 基本流畅，≥ 40 t/s 非常跟手；单用户 Decode 每生成 1 个 Token 都要把整份活跃权重读一遍，几乎总是受限于内存/显存带宽。',
    linkLabel: '去性能分析总览对比',
    linkHref: '#profiler/overview',
  },
  {
    id: 'prefill',
    term: '输入处理速度 (Prefill)',
    en: 'tokens/s · pp512',
    category: 'throughput',
    scope: '通用',
    summary: '模型一次性并行“读完”你的提问和长上下文的速度，决定开始回复前的等待时间。',
    formula: 'Prefill (t/s) = 输入 Prompt Token 数 ÷ 首阶段计算耗时（秒）',
    howToRead: '输入 512–8192 Token 可以合并成大矩阵乘法，算术强度高，主要由 CPU SIMD / GPU Tensor Core 算力决定。Prefill 越快，长文档首字响应越短。',
    linkLabel: '查看 CPU / GPU 对比',
    linkHref: '#profiler/overview',
  },
  {
    id: 'ttft',
    term: '首 Token 延迟 (TTFT)',
    en: 'Time To First Token · ms',
    category: 'throughput',
    scope: 'GPU',
    summary: '发出请求到屏幕上蹦出第一个字的总等待时间，包含排队时间 + Prefill 计算时间。',
    formula: 'TTFT ≈ 排队等待时间 + (Prompt 长度 ÷ Prefill 速度)',
    howToRead: '交互式聊天建议 TTFT < 500 ms；并发压测中 TTFT 突然飙升说明请求开始在服务端排队，已逼近并发承载上限。',
    linkLabel: '查看 GPU 并发压测',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'itl',
    term: 'Token 间隔 (ITL / TPOT)',
    en: 'Inter-Token Latency · ms',
    category: 'throughput',
    scope: 'GPU',
    summary: '相邻两个生成 Token 之间的平均时间间隔，近似等于单用户 Decode 速度的倒数。',
    formula: 'ITL (ms) = (末字时间 − 首字时间) ÷ (生成 Token 数 − 1)',
    howToRead: 'ITL = 20 ms 对应单用户 50 t/s，ITL = 50 ms 对应 20 t/s。在多路并发服务中用于保证每位用户的阅读体验不掉帧。',
    linkLabel: '查看 GPU 并发压测',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'p95_p99',
    term: '尾延迟 (P95 / P99)',
    en: '95th / 99th Percentile Latency · ms',
    category: 'throughput',
    scope: 'GPU',
    summary: '95% 或 99% 的请求都能在该时间内完成，用来捕捉最慢那一批长尾卡顿。',
    formula: '将所有请求端到端耗时升序排列，取第 ⌈0.95N⌉ / ⌈0.99N⌉ 个值',
    howToRead: '平均延迟好看但 P99 暴涨，往往说明高并发时出现了显存碎片、批处理调度抖动或功耗/温度瞬时降频。',
    linkLabel: '查看 GPU 并发压测',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'batch_ubatch',
    term: '批大小与微批 (Batch / ubatch)',
    en: '-b / -ub · llama.cpp',
    category: 'throughput',
    scope: '通用',
    summary: '一次送入计算图的逻辑批大小（Batch）与单次内核实际并行处理的物理微批（ubatch）。',
    formula: 'Prefill 算术强度 ∝ min(Prompt, ubatch)',
    howToRead: '增大 Batch（如 128 → 512）可显著拉升 GPU Prefill 吞吐；对单流 Decode 影响较小，过大则额外增加显存/内存临时缓冲。',
    linkLabel: '查看 GPU Batch 扫描',
    linkHref: '#profiler/gpu',
  },

  // 2. Roofline & Bottlenecks
  {
    id: 'arithmetic_intensity',
    term: '算术强度 (Arithmetic Intensity)',
    en: 'FLOP / Byte',
    category: 'roofline',
    scope: '通用',
    summary: '每从内存或显存搬运 1 字节数据，平均执行多少次浮点运算，是判断“卡带宽还是卡算力”的标尺。',
    formula: 'I = 单 Token 浮点运算量 (≈ 2 × 活跃参数) ÷ 单 Token 访存字节数',
    howToRead: '单流 Decode 的 I 通常仅 2–4 FLOP/B（极度偏带宽侧）；Prefill（Batch=512）的 I 可达数百至上千 FLOP/B（进入算力侧）。',
    linkLabel: '查看 CPU Roofline',
    linkHref: '#profiler/cpu',
  },
  {
    id: 'ridge_point',
    term: 'Roofline 性能模型与拐点 (I*)',
    en: 'Roofline Ridge Point · FLOP/Byte',
    category: 'roofline',
    scope: '通用',
    summary: '用“带宽斜坡 + 算力天花板”两条线刻画硬件物理极限，交点 I* 左侧卡带宽、右侧卡算力。',
    formula: '拐点 I* = 硬件峰值算力 (GFLOP/s) ÷ 实测带宽 (GB/s)；可达算力 ≤ min(Peak, I × BW)',
    howToRead: '工作点靠近拐点左侧的斜线，通常说明带宽接近饱和。图中的菱形表示单 token 生成时各权重格式的估算上限。Q8_0、Q4_0、Q3_K 包含量化块开销，每个权重按 2 FLOP 计算，未计入 KV 读写、激活和解量化开销。实际速度还取决于推理内核。',
    linkLabel: '查看 GPU 多精度 Roofline',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'attainment',
    term: '估算上限达成率',
    en: 'Ceiling Attainment · %',
    category: 'roofline',
    scope: '通用',
    summary: '实际生成速度占硬件实测带宽理论速度上限的百分比，衡量当前推理引擎压榨硬件的效率。',
    formula: '估算上限 = 实测读带宽 ÷ 活跃权重大小；达成率 = 实测 Decode ÷ 估算上限 × 100%',
    howToRead: '大模型（7B–32B）达成率 70%–90% 属优秀；< 50% 通常因小模型并行度不足、线程/后端配置欠佳或存在限频；> 100% 说明小模型部分权重常驻 L2/L3 缓存复用。',
    linkLabel: '查看上限对照',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'gpu_bottlenecks',
    term: '8 维度 GPU 瓶颈诊断矩阵',
    en: 'Multi-Evidence GPU Bottleneck Diagnosis',
    category: 'roofline',
    scope: 'GPU',
    summary: '综合 Roofline、显存占比、NVML 功耗/温度/限频标志与 PCIe 实测，把 GPU 瓶颈拆成 8 个独立维度并标明可信度。',
    formula: '8 维度：显存带宽 · GPU 算力 · 显存容量 · PCIe 传输 · 并行度不足 · CPU 供给 · 功耗限制 · 温度限制',
    howToRead: '不能只看 GPU 利用率下结论！例如 0.5B 小模型单流跑在 RTX 3060 上，虽处于带宽侧，但实测仅吃掉 27% 显存带宽，根因是「并行度不足」，改测多路并发即可大幅提速。',
    linkLabel: '查看 GPU 瓶颈诊断',
    linkHref: '#profiler/gpu',
  },

  // 3. Memory, Bandwidth & Bus
  {
    id: 'theoretical_vs_measured_bw',
    term: '理论带宽 vs 实测持续读带宽',
    en: 'GB/s (10⁹ Bytes/s)',
    category: 'memory',
    scope: '通用',
    summary: '硬件规格算出的理论峰值带宽 vs 微基准实际连续读出来的有效带宽。',
    formula: 'CPU DDR：速率(MT/s) × 8B × 通道数；GPU VRAM：显存位宽 ÷ 8 × 等效频率 × 2',
    howToRead: '台式机/笔记本 DDR 实测通常达到理论值的 65%–85%；现代独显 GDDR6/HBM 实测通常达到理论值的 80%–93%。若远低于此区间，优先检查单通道内存、节能电源计划或显存降频。',
    linkLabel: '对比本机 CPU/GPU 带宽',
    linkHref: '#profiler/overview',
  },
  {
    id: 'stream_triad',
    term: 'STREAM Read / Copy / Triad',
    en: 'Memory Microbenchmark Kernels',
    category: 'memory',
    scope: '通用',
    summary: '经典的内存/显存流式压力测试基准，分别模拟纯读取、纯拷贝和“读×2 + 乘加 + 写×1”混合访存。',
    formula: 'Read = 1×N/t；Copy = 2×N/t；Triad (a[i]=b[i]+s·c[i]) = 3×N/t',
    howToRead: '大模型推理 Decode 阶段以读取权重为主，最贴近持续读 Read；Triad 则更接近带残差连接、KV 更新等读写混合的真实算子带宽。',
    linkLabel: '查看 CPU / GPU 带宽测试',
    linkHref: '#profiler/cpu',
  },
  {
    id: 'cache_hierarchy',
    term: '缓存与存储层级 (L1 / L2 / L3 / Shared / VRAM)',
    en: 'Cache Hierarchy Bandwidth & Latency',
    category: 'memory',
    scope: '通用',
    summary: '通过从小到大扫描工作集（8 KiB → 64 MiB），画出每级缓存容量拐点上的带宽跳降与延迟跳升。',
    formula: '越靠近计算核心容量越小但越快：Shared/L1 (~TB/s, 15–40ns) → L2 → L3 → 主存/显存 (~300ns)',
    howToRead: '当模型单层权重或 KV Cache 超过 L2/L3 容量时，访存延迟陡增、带宽回落到主存/显存基线，这就是曲线出现阶梯悬崖的物理含义。',
    linkLabel: '查看 GPU 缓存层级',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'pointer_chasing',
    term: '指针追踪延迟 (Pointer Chasing)',
    en: 'Random Access Latency · ns',
    category: 'memory',
    scope: '通用',
    summary: '把内存/显存连成一条随机单链表，每次访存必须等上一次结果回来才能发起，消除预取器干扰测出真实延迟。',
    formula: '平均延迟 (ns) = 总耗时 (ns) ÷ 串行跳转步数',
    howToRead: 'CPU L1 约 1–2 ns、L3 约 15–30 ns、DRAM 约 70–120 ns；GPU Shared 约 15–25 ns、L1 约 25–45 ns、L2 约 120–200 ns、VRAM 约 280–400 ns。',
    linkLabel: '查看缓存延迟曲线',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'pcie_transfer',
    term: 'PCIe 传输带宽与小包延迟 (H2D / D2H / Duplex)',
    en: 'Host ↔ Device DMA · GB/s & μs',
    category: 'memory',
    scope: '混合',
    summary: 'CPU 内存与 GPU 显存之间通过 PCIe 总线拷贝数据的速率（上传 H2D、回传 D2H、双向并发）与单次启动延迟。',
    formula: 'PCIe 有效理论上限 ≈ 通道数 × 单道有效率（Gen3 ≈ 0.985、Gen4 ≈ 1.97、Gen5 ≈ 3.94 GB/s/lane）',
    howToRead: 'PCIe 带宽（10–25 GB/s）通常只有显存带宽（300–900 GB/s）的 1/20 到 1/50。全卡卸载时只在加载模型用一次；半卸载（混合推理）时每层都要跨总线，极易拖慢全局。',
    linkLabel: '查看 PCIe 与混合推理',
    linkHref: '#profiler/hybrid',
  },
  {
    id: 'mmap_rss',
    term: '常驻内存与 Linux mmap 映射 (RSS)',
    en: 'Process Peak RSS · MiB',
    category: 'memory',
    scope: '通用',
    summary: '推理进程实际占用的物理内存峰值。Linux 下 llama.cpp 默认用 mmap 映射模型文件，全卡卸载也会把权重计入宿主机 RSS。',
    formula: 'Linux GPU 宿主机估算 ≈ 模型权重 + 512 MiB；Windows GPU 暂存 ≈ 20% 权重 + 开销',
    howToRead: '租用高显存、低内存云服务器（如 24G 显存 + 16G 内存）时要格外注意：32B Q4 模型在 Linux 上 mmap 需约 19.4 GiB 宿主机内存，即使显存装得下也可能触发宿主机 OOM。',
    linkLabel: '前往模型适配评估',
    linkHref: '#fit',
  },

  // 4. Compute, Architecture & Quantization
  {
    id: 'multi_precision',
    term: '多精度矩阵算力 (FP32 / TF32 / FP16 / BF16 / INT8)',
    en: 'TFLOP/s vs TOPS',
    category: 'compute',
    scope: 'GPU',
    summary: '不同数值精度下 GPU 通过 cuBLAS 矩阵乘法能达到的实测算力峰值。',
    formula: 'N×N 矩阵乘法算力 = 2N³ ÷ 耗时（浮点计 TFLOP/s，整数计 TOPS）',
    howToRead: 'FP32 反映通用 CUDA 核心算力；TF32/FP16/BF16/INT8 反映 Tensor Core 矩阵加速能力。注意 Q4 模型并非全程纯 INT4 计算，而是解量化后结合 FP16 / 整数指令执行。',
    linkLabel: '查看多精度算力柱图',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'simd_isa',
    term: 'CPU SIMD 指令集与向量化内核',
    en: 'AVX2 / FMA / AVX-VNNI / AVX-512',
    category: 'compute',
    scope: 'CPU',
    summary: 'CPU 单条指令同时处理多个数据的能力（256-bit AVX2 / 512-bit AVX-512），直接决定 CPU 侧 Prefill 与量化点积效率。',
    formula: '理论 FP32 GFLOP/s ≈ 物理核 × 主频(GHz) × (SIMD位宽÷32) × 2(FMA) × 发射口',
    howToRead: '服务器至强（AVX-512）即便核心少，Prefill 算力也可追平多核桌面端；同时需确认 llama.cpp 加载了匹配本机微架构的 CPU 动态库（如 alderlake / icelake）。',
    linkLabel: '查看 CPU SIMD 与拓扑',
    linkHref: '#profiler/cpu',
  },
  {
    id: 'sm_tensor_core',
    term: 'GPU 架构、SM、CUDA Core 与 Tensor Core',
    en: 'Streaming Multiprocessor · Warp',
    category: 'compute',
    scope: 'GPU',
    summary: 'SM 是 GPU 的独立计算簇，内含通用标量/浮点单元（CUDA Core）和专用矩阵乘加单元（Tensor Core），以 32 线程为 1 个 Warp 调度。',
    formula: 'SM 数量 × 每 SM 核心数 = 总核心；Compute Capability (如 SM 8.6) 决定支持的精度与 FlashAttention',
    howToRead: 'SM 8.0+（Ampere 及更新）原生支持 BF16、TF32 与高效 FlashAttention；SM 8.9+（Ada / Hopper）新增 FP8 Tensor Core。',
    linkLabel: '查看 GPU 架构规格',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'quant_bpw',
    term: '量化方案、平均位宽 (bpw) 与精度损失',
    en: 'Q4_K_M / Q5_K_M / Q8_0 · Bits Per Weight',
    category: 'compute',
    scope: '通用',
    summary: '用更少的比特数压缩模型权重以减小体积并成倍加速 Decode，bpw 表示平均每个参数占用的比特数。',
    formula: '权重体积 (GB) ≈ 参数量(B) × bpw ÷ 8；Decode 理论速度 ∝ 1 ÷ bpw',
    howToRead: 'Q4_K_M（~4.85 bpw）是速度与质量甜点（困惑度仅增 ~1.1%）；显存充裕追求近无损选 Q5_K_M / Q6_K；Q2_K / Q3 虽快但逻辑与代码能力明显退化。',
    linkLabel: '查看排行榜量化对比',
    linkHref: '#leaderboard',
  },
  {
    id: 'kv_cache',
    term: 'KV Cache 与上下文内存占用',
    en: 'Key-Value Cache · FP16 / Q8_0 / Q4_0',
    category: 'memory',
    scope: '通用',
    summary: '推理时，模型会缓存历史 token 的 Key 和 Value 向量。上下文越长，需要缓存的数据通常越多。',
    formula: 'FP16 KV 字节数 = 对齐后的 token 数 × 使用 KV 的层数 × KV 头数 × (dim_K + dim_V) × 2',
    howToRead: '估算按 256 个 token 向上对齐。每 32 个元素，FP16 占 64 字节，Q8_0 占 34 字节，Q4_0 占 18 字节。权重量化与 KV 精度可以分别选择。混合架构的循环状态单独计算，实际分配可在实验日志中查看。',
    linkLabel: '查看内存占用',
    linkHref: '#profiler/memory',
  },

  // 5. Scaling, Hybrid & Energy
  {
    id: 'thread_scaling_amdahl',
    term: '多线程并行效率与 Amdahl 串行比例 (f)',
    en: 'Speedup / Parallel Efficiency / Serial Fraction',
    category: 'scaling',
    scope: 'CPU',
    summary: '衡量把 CPU 线程从 1 加到 N 后实际提速多少，以及其中无法并行化的串行/带宽瓶颈占比 f。',
    formula: '加速比 S = V(N)/V(1)；并行效率 = S/N；Amdahl f = (1/S − 1/N) ÷ (1 − 1/N)',
    howToRead: 'CPU Decode 通常在物理大核数（4–8T）附近就吃满 DDR 带宽，再开超线程（SMT）或拉满能效核（E-Core）反而因缓存争抢和调度抖动掉速。',
    linkLabel: '查看 CPU 线程扩展',
    linkHref: '#profiler/cpu',
  },
  {
    id: 'concurrency_scaling',
    term: '并发扩展：个人最快 vs 服务最高吞吐',
    en: 'Multi-User Concurrency · llama-server',
    category: 'scaling',
    scope: 'GPU',
    summary: '同时发起多路请求让 GPU 一次读取权重服务多个用户，把 Decode 阶段从访存受限推向更高算术强度。',
    formula: '聚合总吞吐 = Σ 各用户 Decode；单用户速度 = 总吞吐 ÷ 并发数',
    howToRead: '个人本地用选 1 并发（最低 TTFT、最快单人阅读）；多人/API 部署找“总吞吐最高且 P95 延迟可接受”的并发拐点。',
    linkLabel: '查看 GPU 并发压测',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'hybrid_offload',
    term: '混合推理与 GPU 卸载层数 (ngl)',
    en: 'CPU + GPU Layer Offloading',
    category: 'scaling',
    scope: '混合',
    summary: '当模型大于显存时，把部分 Transformer 层放进 GPU、其余留在 CPU 内存协同推理。',
    formula: '单步总耗时 ≈ GPU层耗时 + CPU层耗时 + 跨 PCIe 同步开销',
    howToRead: '提速呈明显非线性：只要还有层留在 CPU，慢速的 CPU 带宽就会拖住整体，直到接近全层卸载才会出现速度跃升。扫描 0 → N → 全部可找到显存不爆的最优层数。',
    linkLabel: '查看混合推理扫描',
    linkHref: '#profiler/hybrid',
  },
  {
    id: 'energy_cost',
    term: '能效比与百万 Token 推理成本',
    en: 'Token/J · J/Token · ￥/1M Tokens',
    category: 'scaling',
    scope: 'GPU',
    summary: '衡量每消耗 1 焦耳电能生成多少 Token，以及按当地电价或云服务器小时租金折算每百万 Token 的真实成本。',
    formula: 'Token/J = 吞吐 ÷ 平均功率(W)；每百万 Token 电费 = 电价(元/度) × (J/Token) ÷ 3.6',
    howToRead: '注意区分「GPU 整卡功耗（NVML 传感器）」与「整机功耗」。高吞吐大卡未必最省电，而服务器租用成本直接由「小时租金 ÷ 吞吐」决定。',
    linkLabel: '查看 GPU 能效分析',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'gpu_telemetry_scope',
    term: '整卡显存、功耗采样口径与 PCIe 链路',
    en: 'NVML Whole-Card Telemetry & Pinned DMA',
    category: 'memory',
    scope: 'GPU',
    summary: '显存占用、利用率与功耗由 NVML / nvidia-smi 按整卡采集，PCIe 带宽由锁页 DMA 实测。',
    formula: '整卡读数 = 当前推理进程 + 同卡其他进程；不含 CPU、主板与电源损耗',
    howToRead: '实时监控曲线保留最近 60 个时间点；若功耗墙或温度触发降频，降频状态会高亮提示。PCIe 测试同时测大块 H2D / D2H / 双向并发吞吐与 1 B 小包往返延迟。',
    linkLabel: '查看 GPU 实时监控',
    linkHref: '#profiler/gpu',
  },
  {
    id: 'multi_gpu_scaling',
    term: '多卡扩展加速比与并行效率',
    en: 'Multi-GPU Layer Split Scaling · E007',
    category: 'scaling',
    scope: 'GPU',
    summary: '从主卡起逐张加入选定显卡，按均等比例拆分模型层并全部卸载，评估多卡叠加收益。',
    formula: '加速比 = N 卡速度 ÷ 单卡速度；扩展效率 = 加速比 ÷ 卡数 × 100%',
    howToRead: '流水线层拆分在单流请求下受跨卡通信与同步影响，速度常低于线性倍增；多卡最核心的价值是合并显存容量以运行超大参数模型。',
    linkLabel: '前往多卡扩展测试',
    linkHref: '#benchmark/E007',
  },

  // 6. Test & Optimization Methodology
  {
    id: 'e001_e007_protocol',
    term: '基准测试项目与测量口径 (E001–E007)',
    en: 'Standardized Benchmark Suite Protocols',
    category: 'methodology',
    scope: '通用',
    summary: '所有模型跑分统一在「基准测试」发起并串行排队执行，避免多任务同时争抢 CPU / GPU 资源。',
    formula: 'E001 线程 · E002 GPU标准(5次中位数) · E003 卸载层数 · E004 Batch · E005 上下文 · E006 并发 · E007 多卡',
    howToRead: '以下为默认设置。E001 使用 512 输入 + 128 生成（Batch 2048），建议 5 次取中位数，含 1 线程才算加速比；E002 使用 Batch/微批 512 独立重加载测 5 次；E003 中 0 为纯 CPU、999 为全部卸载，以实际卸载层数为准；E004 扫描 32–8192（默认输入 512，Roofline 取生成最快档位）；E005 预填 32–131072 后单测生成 128 Token，未验证长度不计成绩；E006 启临时 llama-server 预热后测 3 轮（每请求 32 Token），P95/P99 按请求总耗时统计仅作初步比较。',
    linkLabel: '前往基准测试中心',
    linkHref: '#benchmark',
  },
  {
    id: 'experiment_comparison',
    term: '多实验对照与测量波动',
    en: 'Experiment comparison',
    category: 'methodology',
    scope: '通用',
    summary: '在实验历史中勾选两组或更多记录，选一组作为基线。切换基线或扫描档位后，图表和配置差异会一起更新。',
    formula: '相对变化 = (本组数值 ÷ 基线数值 − 1) × 100%。基线为零或缺少数据时不计算百分比。',
    howToRead: '条形长度对应各组报告值，工形线标出多次测量的最小值和最大值。波动范围不能替代置信区间。输入与生成速度越高越好，功耗、内存和延迟越低越好。多项参数一起变化时，先固定其他条件再判断单项设置的影响。',
    linkLabel: '选择实验',
    linkHref: '#history',
  },
  {
    id: 'bayesian_gp',
    term: '自动调优策略：贝叶斯优化 (GP) 与覆盖初筛',
    en: 'ARD Matérn-5/2 GP + EI & ABBA Validation',
    category: 'methodology',
    scope: '通用',
    summary: '采用「先初筛探索、再交替复测」两阶段流程，在有限时间预算内稳定找准最优推理配置。',
    formula: '最多初筛 128 组 → 初筛前 2 名 + 合格基线进行 2–10 轮 ABBA 交替复测 → 按中位数定胜负',
    howToRead: '覆盖初筛按确定性拉丁覆盖 + 单因子对照（OFAT）顺序执行，完全可复现；贝叶斯优化先采样初始种子，再以 ARD Matérn-5/2 高斯过程拟合代理模型并用 Expected Improvement 推荐高潜力组合。ABBA 交替排程可抵消机身温漂与后台波动。',
    linkLabel: '前往自动调优',
    linkHref: '#optimizer',
  },
  {
    id: 'balanced_score',
    term: '调优目标、综合速度与性能约束',
    en: 'Tuning Objectives, Constraints & KV Quant',
    category: 'methodology',
    scope: '通用',
    summary: '支持按文本生成、输入处理或综合速度寻优，并可附加内存与最低吞吐硬约束自动淘汰不合规配置。',
    formula: '综合速度 (组/s) = 1 ÷ (512 / Prefill + 128 / Decode)；固定负载 512 输入 + 128 生成',
    howToRead: '基线取各项首选值（标记为 C01）；权重量化会自动匹配同架构同参数的其他本地 GGUF 进行跨量化联合搜索；KV 缓存对 K/V 使用相同精度，选 Q8_0 / Q4_0 时会自动开启 Flash Attention。',
    linkLabel: '配置自动调优目标',
    linkHref: '#optimizer',
  },
  {
    id: 'fit_and_leaderboard',
    term: '模型适配预检与排行榜脱敏口径',
    en: 'Fit Estimation & Sanitized Leaderboard',
    category: 'methodology',
    scope: '通用',
    summary: '模型适配先估算权重与 KV 占用再实测验证；排行榜仅保留脱敏后的硬件规格、模型与实测吞吐。',
    formula: '性价比 (t/s·千￥) = Decode t/s ÷ (参考价 / 1000)；脱敏剥离本地路径、主机名与用户名',
    howToRead: '模型适配预检为资源紧张或超上下文上限的项将自动跳过，实测以中位数与波动区间展示并记录进程内存/显存峰值。排行榜的量化散点图越靠右上角代表精度与速度兼优，气泡面积代表权重体积；性价比页支持直接改参考价实时重算。',
    linkLabel: '查看公开排行榜',
    linkHref: '#leaderboard',
  },
]

const DOC_MAP = new Map(METRIC_DOCS.map((d) => [d.id, d]))

export function MetricHelp({ id, label }: { id: string; label?: string }) {
  const [open, setOpen] = useState(false)
  const [pos, setPos] = useState<{ left: number; top: number; width: number } | null>(null)
  const wrapRef = useRef<HTMLSpanElement>(null)
  const btnRef = useRef<HTMLButtonElement>(null)
  const popRef = useRef<HTMLDivElement>(null)
  const doc = DOC_MAP.get(id)

  useEffect(() => {
    if (!open) return
    const place = () => {
      const rect = btnRef.current?.getBoundingClientRect()
      if (!rect) return
      const width = Math.min(360, window.innerWidth - 24)
      const left = Math.max(12, Math.min(rect.left, window.innerWidth - width - 12))
      const popH = popRef.current?.offsetHeight || 240
      const below = rect.bottom + 8
      const top =
        below + popH <= window.innerHeight - 12
          ? below
          : Math.max(12, rect.top - popH - 8)
      setPos({ left, top, width })
    }
    place()
    const raf = window.requestAnimationFrame(place)
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) setOpen(false)
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    window.addEventListener('resize', place)
    window.addEventListener('scroll', place, true)
    return () => {
      window.cancelAnimationFrame(raf)
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
      window.removeEventListener('resize', place)
      window.removeEventListener('scroll', place, true)
    }
  }, [open])

  if (!doc) return null

  return (
    <span className="metric-help" ref={wrapRef}>
      <button
        ref={btnRef}
        type="button"
        className="metric-help-btn"
        aria-label={`查看「${label || doc.term}」指标说明`}
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation()
          setOpen((v) => !v)
        }}
      >
        <HelpCircle size={15} />
      </button>
      {open && (
        <div
          ref={popRef}
          className="metric-popover"
          role="dialog"
          aria-label={doc.term}
          style={pos ? { left: pos.left, top: pos.top, width: pos.width } : undefined}
        >
          <div className="row space">
            <div>
              <b>{doc.term}</b>
              <small className="metric-en">{doc.en}</small>
            </div>
            <button type="button" className="metric-close" aria-label="关闭说明" onClick={() => setOpen(false)}>
              <X size={14} />
            </button>
          </div>
          <p className="metric-summary">{doc.summary}</p>
          <div className="metric-formula">{doc.formula}</div>
          <p className="metric-tip"><strong>怎么看：</strong>{doc.howToRead}</p>
          <a className="metric-more" href={'#docs/' + doc.id} onClick={() => setOpen(false)}>
            查看完整指标文档 <ArrowRight size={13} />
          </a>
        </div>
      )}
    </span>
  )
}

export function MetricDocsPage({ focusId }: { focusId?: string }) {
  const [query, setQuery] = useState('')
  const [category, setCategory] = useState<MetricCategory | 'all'>('all')
  const [scope, setScope] = useState<MetricScope | '全部'>('全部')

  useEffect(() => {
    if (!focusId) return
    setQuery('')
    setCategory('all')
    setScope('全部')
    window.setTimeout(() => {
      const el = document.getElementById('metric-doc-' + focusId)
      if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    }, 60)
  }, [focusId])

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return METRIC_DOCS.filter((d) => {
      if (category !== 'all' && d.category !== category) return false
      if (scope !== '全部' && d.scope !== scope) return false
      if (!q) return true
      return [d.term, d.en, d.summary, d.formula, d.howToRead].some((s) => s.toLowerCase().includes(q))
    })
  }, [query, category, scope])

  return (
    <div className="docs-page">
      <section className="card pad docs-intro">
        <div className="row space wrap">
          <div>
            <h2 className="row"><Compass size={18} className="accent-icon" />30 秒看懂本地 AI 推理性能</h2>
            <p>无论是 CPU 还是 GPU，分析本地大模型推理瓶颈只需要按下面三步排查：</p>
          </div>
          <a className="btn" href="#profiler/overview"><BookOpen size={15} />返回性能分析总览</a>
        </div>
        <div className="docs-steps">
          <div className="docs-step">
            <span className="step-num">01</span>
            <b>先看装不装得下（容量）</b>
            <p>显存/内存是否覆盖「权重 + KV Cache + 开销」；Linux 下 GPU 全卸载仍需注意 mmap 宿主机内存。</p>
          </div>
          <div className="docs-step">
            <span className="step-num">02</span>
            <b>再分阶段看瓶颈（Roofline）</b>
            <p>单流 <strong>Decode</strong> 算术强度极低，拼的是显存/内存带宽；长输入 <strong>Prefill</strong> 算术强度高，拼的是 SIMD / Tensor Core 算力。</p>
          </div>
          <div className="docs-step">
            <span className="step-num">03</span>
            <b>对比上限找优化空间（达成率）</b>
            <p>用「实测速度 ÷ 实测带宽估算上限」定位差距：低达成率排查小模型并行度、CPU 线程、PCIe 跨总线或功耗/温度降频。</p>
          </div>
        </div>
      </section>

      <section className="card pad docs-filter">
        <div className="docs-search-row">
          <div className="docs-search">
            <Search size={16} />
            <input
              type="text"
              placeholder="搜索指标名、英文缩写或公式（如 Roofline、TTFT、Triad、PCIe、bpw、Amdahl）…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button type="button" className="metric-close" aria-label="清除搜索" onClick={() => setQuery('')}>
                <X size={14} />
              </button>
            )}
          </div>
          <div className="switch">
            {(['全部', '通用', 'CPU', 'GPU', '混合'] as const).map((s) => (
              <button key={s} type="button" className={scope === s ? 'on' : ''} onClick={() => setScope(s)}>
                {s}
              </button>
            ))}
          </div>
        </div>
        <div className="docs-cats row wrap">
          {METRIC_CATEGORIES.map((c) => (
            <button
              key={c.key}
              type="button"
              className={'doc-cat-pill' + (category === c.key ? ' on' : '')}
              onClick={() => setCategory(c.key)}
            >
              {c.label}
              <small>
                {c.key === 'all'
                  ? METRIC_DOCS.length
                  : METRIC_DOCS.filter((d) => d.category === c.key).length}
              </small>
            </button>
          ))}
        </div>
      </section>

      {filtered.length === 0 ? (
        <div className="card empty">
          <h3>没有匹配的指标词条</h3>
          <p>请换个关键词或重置分类筛选。</p>
        </div>
      ) : (
        <div className="docs-grid">
          {filtered.map((d) => (
            <article
              key={d.id}
              id={'metric-doc-' + d.id}
              className={'card pad doc-card' + (focusId === d.id ? ' highlighted' : '')}
            >
              <div className="row space wrap">
                <div>
                  <h3>{d.term}</h3>
                  <small className="metric-en">{d.en}</small>
                </div>
                <span className={'tag scope-' + d.scope}>{d.scope}</span>
              </div>
              <p className="doc-summary">{d.summary}</p>
              <div className="metric-formula">{d.formula}</div>
              <p className="doc-tip"><strong>怎么解读：</strong>{d.howToRead}</p>
              <div className="doc-foot">
                <a href={d.linkHref}>{d.linkLabel} →</a>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  )
}
