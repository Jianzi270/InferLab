type N = number | null
type Identity = {
  index: number
  uuid: string
  name: string
  source: 'nvml' | 'nvidia-smi'
  memory_total_mib: N
  pci_bus_id: string | null
  power_limit_w: N
}
export type GpuDevice = Identity & {
  cuda_cores: N
  theoretical_bw_gbs: N
  driver_version: string | null
  compute_capability: string | null
  architecture: string | null
  memory_bus_width_bits: N
  max_core_mhz: N
  max_memory_mhz: N
  pcie_max_gen: N
  pcie_max_width: N
}
export type GpuSample = Identity & {
  pcie_tx_kib_s?: N
  pcie_rx_kib_s?: N
  timestamp: number
  memory_used_mib: N
  memory_free_mib: N
  util_pct: N
  memory_util_pct: N
  power_w: N
  temperature_c: N
  core_mhz: N
  memory_mhz: N
  pcie_gen: N
  pcie_width: N
  throttle_reasons: string[] | null
  throttled: boolean | null
  energy_mj: N
}
export type GpuCacheTier = {
  latency_ns: N
  read_bw_gbs: N
}
export type GpuProfile = {
  id: string
  started: string
  engine: string
  mode: 'quick' | 'full'
  duration_s: number
  device: {
    index: number
    name: string
    uuid: string
    pci_bus_id: string
    compute_capability: string
    architecture: string
    sm_count: number
    warp_size: number
    l2_bytes: number
    shared_mem_per_sm_bytes: number
    total_bytes: number
    memory_bus_bits: N
    memory_clock_mhz: N
    max_clock_mhz: N
    driver_version: string | number
    runtime_version: string | number
    cuda_cores?: N
    tensor_cores?: N
    tensor_core_gen?: string | null
    features?: Record<string, boolean>
  }
  summary: {
    measured_read_gbs: N
    measured_write_gbs?: N
    measured_copy_gbs?: N
    measured_triad_gbs?: N
    theoretical_bw_gbs: N
    peak_fp32_tflops: N
    peak_tf32_tflops?: N
    peak_fp16_tflops: N
    peak_bf16_tflops?: N
    peak_int8_tops?: N
    shared_latency_ns?: N
    cache_levels?: {
      shared_latency_ns?: N
      l1?: GpuCacheTier | null
      l2?: GpuCacheTier | null
      vram?: GpuCacheTier | null
    }
  }
  bandwidth: { size_mib: number; read_gbs: N; write_gbs: N; copy_gbs: N; triad_gbs: N }[]
  compute: { precision: string; n: number; rate: number; unit: string }[]
  pcie: { size_mib: number; h2d_gbs: N; d2h_gbs: N; bidirectional_gbs: N; h2d_us: N; d2h_us: N } | null
  p2p: { peer_index: number; name: string; gbs: N }[]
  cache: { size_kib: number; latency_ns: N; read_bw_gbs?: N }[]
  warnings: string[]
}
export type GpuPerGpuStat = {
  uuid: string
  peak_mib: N
  avg_power_w: N
  peak_power_w?: N
  power_limit_w?: N
  util_pct: N
  peak_util_pct?: N
  mem_util_pct?: N
  peak_temp_c?: N
  avg_core_mhz?: N
  throttle_reasons: string[]
}
export type GpuRow = {
  backend?: {
    build_number?: number
    build_commit?: string
    backends?: string
    cpu_info?: string
    devices?: string
    n_ubatch?: number
    type_k?: string
    type_v?: string
    flash_attn?: number | 'auto' | 'on' | 'off'
  }
  sample?: number
  prefill_min?: number
  prefill_max?: number
  decode_min?: number
  decode_max?: number
  context_tokens?: number
  verified?: boolean
  process_peak_mib?: N
  layers: number
  batch: number
  devices: string[]
  error: string | null
  decode: N
  prefill: N
  peak_mib: N
  avg_power_w: N
  peak_power_w: N
  tokens_per_j: N
  duration_s: number
  per_gpu: GpuPerGpuStat[]
  concurrency?: number
  ttft_ms?: N
  itl_ms?: N
  p95_ms?: N
  p99_ms?: N
  offloaded?: number | null
  total_layers?: number | null
  request_count?: number
  generated_tokens?: number
  buffers_mib?: Record<string, number>
}
export type GpuRun = {
  id: string
  model_bytes?: number
  started: string
  kind: 'single' | 'hybrid' | 'multi' | 'load' | 'standard' | 'context'
  samples?: GpuRow[]
  status?: string
  error?: string | null
  code?: string
  config?: {
    batch: number
    levels: number[]
    uuids: string[]
    prompt?: number | null
    generation?: number
    depth?: number
    context?: number | null
    ubatch?: number | null
    kv_cache?: 'f16' | 'q8_0' | 'q4_0'
    repeats?: number
  }
  prompt_tokens?: number
  generated_tokens?: number
  repeats?: number
  uuid: string
  device_name: string
  devices: GpuDevice[]
  model: string
  backend: string
  threads: number
  rows: GpuRow[]
}
export type GpuState = {
  devices: GpuDevice[]
  samples: GpuSample[]
  error: string | null
  status: {
    id: string | null
    status: 'idle' | 'running' | 'failed' | 'completed' | 'cancelled'
    error: string | null
    progress: string
    kind: string
  }
  profiles: GpuProfile[]
  runs: GpuRun[]
}
export type GpuBottleneckDim = {
  type: string
  label: string
  status: 'primary' | 'secondary' | 'clear' | 'unmeasured'
  confidence: 'high' | 'medium' | 'low'
  evidence: string
  recommendation: string
}
export type GpuBottleneck = {
  primary_type: string
  primary_label: string
  primary_confidence: 'high' | 'medium' | 'low'
  primary_evidence: string
  primary_recommendation: string
  decode_diagnosis: string
  prefill_diagnosis: string
  dimensions: GpuBottleneckDim[]
}
export type GpuPrecisionPeak = {
  precision: string
  rate: number
  unit: string
  n: number | null
  ridge_point: N
}
export type GpuInsight = {
  title: string
  detail: string
  severity: 'warn' | 'info' | 'tip'
}
export type GpuAnalysis = {
  kind?: 'single'
  run_id: string
  profile_id: string | null
  active_weight_bytes: number
  bytes_per_token: number
  theoretical_bw_gbs?: N
  theoretical_tps?: N
  estimated_tps: N
  actual_tps: number
  attainment_pct: N
  effective_bw_gbs: number
  pcie_theoretical_gbs?: N
  precisions?: GpuPrecisionPeak[]
  bottleneck?: GpuBottleneck
  best: GpuRow
  points: {
    phase: 'decode' | 'prefill'
    batch?: number
    is_best?: boolean
    intensity: number
    tflops: number
    tps: number
    effective_bw_gbs?: number
  }[]
  insights: GpuInsight[]
}
export type HybridRowAnalysis = {
  layers: number
  offloaded: number | null
  total_layers: number | null
  gpu_layer_pct: N
  decode: N
  prefill: N
  speedup_vs_cpu: N
  peak_mib: N
  vram_pct: N
  gpu_buffer_mib: number
  cpu_buffer_mib: number
  gpu_weight_pct: N
  avg_power_w: N
  error: string | null
}
export type HybridAnalysis = {
  kind: 'hybrid'
  run_id: string
  profile_id: string | null
  total_vram_mib: N
  cpu_baseline_tps: N
  optimal: HybridRowAnalysis | null
  max_safe_layers: number | null
  failed_count: number
  vram_bw_gbs: N
  pcie_bw_gbs: N
  vram_to_pcie_ratio: N
  rows: HybridRowAnalysis[]
  insights: GpuInsight[]
}
export type LoadAnalysis = {
  kind: 'load'
  run_id: string
  profile_id: string | null
  personal_best: GpuRow
  server_best: GpuRow
  scaling_gain: N
  insights: GpuInsight[]
}
export type MultiAnalysis = {
  kind: 'multi'
  run_id: string
  profile_id: string | null
  best: GpuRow
  speedup: N
  efficiency_pct: N
  insights: GpuInsight[]
}

export function gpuWorkloadText(run: GpuRun): string {
  const c = run.config
  const kv = (c?.kv_cache || 'f16').toUpperCase()
  const batch = run.kind === 'single' ? '按档位' : (c?.batch ?? run.rows[0]?.batch ?? 512)
  const ubatch = c?.ubatch ?? (run.kind === 'single' ? '自动' : Math.min(Number(batch) || 512, 512))
  const parts: string[] = []
  if (run.kind === 'load') {
    parts.push('每路窗口 ' + (c?.context ?? 512))
    parts.push('输入 ' + (c?.prompt ?? '短文本') + ' / 生成 ' + (c?.generation ?? 32))
    if (c?.repeats) parts.push(c.repeats + ' 轮')
  } else if (run.kind === 'context') {
    parts.push('生成 ' + (c?.generation ?? run.generated_tokens ?? 128))
  } else {
    parts.push('输入 ' + (c?.prompt ?? run.prompt_tokens ?? 512) + ' / 生成 ' + (c?.generation ?? run.generated_tokens ?? 128))
    if (c?.depth) parts.push('预填 ' + c.depth)
    if (run.kind === 'standard') parts.push((run.repeats ?? c?.repeats ?? 5) + ' 次')
  }
  parts.push('Batch ' + batch + ' / 微批 ' + ubatch)
  parts.push('KV ' + kv)
  return parts.join(' · ')
}
