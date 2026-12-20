export type Phase = 'prefill' | 'decode'
export type Summary = {
  phase: Phase
  threads: number
  count: number
  complete: boolean
  median_tokens_per_s: number
  min_tokens_per_s: number
  max_tokens_per_s: number
  speedup_vs_1: number | null
}
export type MemoryModule = {
  manufacturer: string | null
  capacity_bytes: number | null
  speed_mts: number | null
  type: string | null
  data_width_bits: number | null
  locator: string | null
}
export type MemorySpec = {
  type: string
  speed_mts: number
  dimm_count: number
  channels: number
  data_width_bits: number
  theoretical_bandwidth_gbs: number
  formula: string
  modules: MemoryModule[]
}
export type SimdInfo = {
  vendor: string
  brand: string
  simd_width_bits: number
  base_mhz: number
  max_mhz: number
  flags: Record<string, boolean>
}
export type CacheDescriptor = {
  level: number
  type: string
  size_bytes: number
  line_size: number
  associativity: number
  instances: number
}
export type CoreClass = {
  efficiency_class: number
  physical_cores: number
  logical_threads: number
  smt: boolean
}
export type TopologyInfo = {
  physical_cores: number
  logical_threads: number
  hybrid: boolean
  core_classes: CoreClass[]
  caches: CacheDescriptor[]
}
export type Hardware = {
  cpu: string
  logical_threads: number
  physical_cores: number
  memory_bytes: number | null
  available_bytes: number | null
  machine: string
  os: string
  python: string
  power_plan: string
  ac_power: boolean | null
  gpus: { name: string; vram_bytes: number | null; source: string }[]
  memory_spec?: MemorySpec
  simd?: SimdInfo
  topology?: TopologyInfo
}
export type Capabilities = {
  bench_path: string | null
  exists: boolean
  loaded_backends: string[]
  active_cpu_dll: string | null
  gpu_devices: string[]
  gpu_offload_supported: boolean
  supported_flags: Record<string, boolean>
  available_builds: { label: string; path: string; backends: string[]; gpu_capable: boolean }[]
  native_probe: { available: boolean; engine: string }
  gpu_hint: string | null
}
export type GgufInfo = {
  version?: number
  file_bytes: number
  tensor_count?: number
  architecture?: string | null
  name: string
  quant_type?: string | null
  quant_breakdown?: Record<string, number>
  total_params?: number
  active_params?: number
  weight_bytes: number
  split_count?: number
  estimated_tensor_sizes?: boolean
  kv_layers?: number | null
  kv_bytes_per_token?: Partial<Record<'f16' | 'q8_0' | 'q4_0', number>>
  recurrent_bytes?: number | null
  sliding_window?: number | null
  active_weight_bytes: number
  tied_embeddings?: boolean
  bits_per_weight?: number | null
  n_layers?: number | null
  embedding_length?: number | null
  feed_forward_length?: number | null
  head_count?: number | null
  head_count_kv?: number | null
  head_dim?: number | null
  value_dim?: number | null
  context_length?: number | null
  vocab_size?: number | null
  expert_count?: number | null
  expert_used_count?: number | null
}
export type BwSweepPoint = {
  threads: number | null
  read_gbs: number
  read_min_gbs: number
  read_max_gbs: number
  copy_gbs: number
  triad_gbs: number
}
export type CacheSweepPoint = {
  size_kib: number
  read_bw_gbs: number
  latency_ns: number | null
}
export type ProfileSummary = {
  theoretical_bw_gbs: number | null
  measured_read_gbs: number | null
  measured_read_threads: number | null
  measured_triad_gbs: number | null
  bw_efficiency_vs_theoretical_pct: number | null
  theoretical_fp32_gflops?: number | null
  peak_compute_gflops: number | null
  peak_compute_threads: number | null
  single_thread_gflops: number | null
  ridge_point_flops_per_byte: number | null
  cache_hierarchy?: {
    l1d_bytes: number | null
    l1d_kib: number | null
    l2_bytes: number | null
    l2_kib: number | null
    l3_bytes: number | null
    l3_mib: number | null
    l3_kib: number | null
  }
  cache_levels?: Record<string, { bw_gbs: number; latency_ns: number | null } | null>
}
export type HardwareProfile = {
  id: string
  schema: number
  mode: string
  started: string
  ended: string
  duration_s: number
  engine: string
  fallback_reason?: string | null
  openmp: boolean
  environment: Hardware
  simd?: SimdInfo
  topology?: TopologyInfo
  bandwidth?: {
    array_bytes: number
    iterations: number
    isa: string
    peak_read_gbs: number
    peak_read_threads: number | null
    peak_triad_gbs: number
    peak_triad_threads: number | null
    sweep: BwSweepPoint[]
  }
  cache_sweep: CacheSweepPoint[]
  compute?: {
    isa: string
    single_thread_gflops: number | null
    peak_gflops: number
    peak_threads: number | null
    sweep: { threads: number | null; gflops: number }[]
  }
  summary: ProfileSummary
}
export type ProfilerState = {
  status: {
    status: string
    mode: string | null
    started: string | null
    ended: string | null
    profile_id: string | null
    error: string | null
  }
  latest: HardwareProfile | null
  history: {
    id: string
    mode: string
    started: string
    duration_s: number
    engine: string
    cpu: string | null
    power_plan: string | null
    summary: ProfileSummary
  }[]
}
export type ProfileAnalysis = {
  workload?: CpuWorkload
  experiment_id: string
  profile_id: string | null
  profile_engine: string | null
  profile_started: string | null
  model: GgufInfo
  ceiling_comparison: {
    theoretical_bw_gbs: number | null
    memory_formula: string | null
    memory_type: string | null
    memory_speed_mts: number | null
    memory_channels: number | null
    measured_bw_gbs: number | null
    measured_bw_threads: number | null
    measured_triad_gbs: number | null
    measured_bw_at_best_decode_gbs: number | null
    bw_vs_theoretical_pct: number | null
    model_file_bytes: number
    model_weight_bytes: number
    active_weight_bytes: number
    decode_bytes_per_token: number
    bits_per_weight: number | null
    estimated_decode_ceiling_tps: number | null
    estimated_decode_ceiling_at_threads_tps: number | null
    theoretical_decode_ceiling_tps: number | null
    actual_decode_tps: number | null
    actual_decode_threads: number | null
    actual_prefill_tps: number | null
    actual_prefill_threads: number | null
    prefill_latency_ms: number | null
    decode_ceiling_attainment_pct: number | null
    decode_ceiling_at_threads_attainment_pct: number | null
    decode_theoretical_attainment_pct: number | null
    achieved_decode_bw_gbs: number | null
    peak_compute_gflops: number | null
    achieved_prefill_gflops: number | null
    prefill_compute_attainment_pct: number | null
    note: string | null
  }
  roofline: {
    has_profile: boolean
    reference_only: boolean
    bw_ceiling_gbs: number | null
    theoretical_bw_gbs: number | null
    compute_ceiling_gflops: number | null
    ridge_point: number | null
    decode_intensity: number
    prefill_intensity: number
    cost_source: string
    curve: { intensity: number; measured_gflops: number; theoretical_gflops: number | null }[]
    points: {
      phase: Phase
      threads: number
      complete: boolean
      tokens_per_s: number
      arithmetic_intensity: number
      achieved_gflops: number
      roof_gflops: number | null
      efficiency_pct: number | null
      effective_bw_gbs: number
      regime: string
    }[]
  }
  scaling: {
    hybrid: boolean
    p_core_physical: number | null
    p_core_logical: number | null
    physical_cores: number | null
    logical_threads: number | null
    rows: {
      phase: Phase
      threads: number
      tokens_per_s: number
      speedup_vs_1: number | null
      parallel_efficiency_pct: number | null
      amdahl_serial_fraction: number | null
      bw_at_threads_gbs: number | null
      bw_speedup_vs_1: number | null
      decode_ceiling_at_threads_tps?: number | null
      decode_attainment_at_threads_pct?: number | null
    }[]
  }
  cache_analysis: {
    hierarchy: {
      l1d_bytes: number | null
      l1d_kib: number | null
      l2_bytes: number | null
      l2_kib: number | null
      l3_bytes: number | null
      l3_mib: number | null
      l3_kib: number | null
    }
    model_to_l3_ratio: number | null
    single_layer_mib: number | null
    single_layer_fits_l3: boolean
    kv_1k_fp16_mib: number | null
    kv_1k_q8_mib: number | null
    kv_1k_q4_mib: number | null
  }
  bottleneck: {
    primary_code: string
    primary_label: string
    decode_diagnosis: string
    prefill_diagnosis: string
    decode_regime: string
    prefill_regime: string
    insights: { severity: 'warn' | 'tip' | 'info'; title: string; detail: string }[]
  }
}
export type ProfileDiff = {
  base: { id: string; started: string | null; mode: string | null; power_plan: string | null }
  target: { id: string; started: string | null; mode: string | null; power_plan: string | null }
  metrics: Record<string, { base: number | null; target: number | null; delta: number | null; delta_pct: number | null }>
  bandwidth_by_threads: {
    threads: number
    base_read_gbs: number | null
    target_read_gbs: number | null
    delta_pct: number | null
  }[]
  cache_diff: Record<
    string,
    {
      base_bw_gbs: number | null
      target_bw_gbs: number | null
      bw_delta_pct: number | null
      base_latency_ns: number | null
      target_latency_ns: number | null
      latency_delta_pct: number | null
    }
  >
  environment_changes: { field: string; base: unknown; target: unknown }[]
}
export type ExperimentDiff = {
  base: { id: string; model: string; started: string | null }
  target: { id: string; model: string; started: string | null }
  best_prefill: { base_tps: number | null; target_tps: number | null; delta_pct: number | null }
  best_decode: { base_tps: number | null; target_tps: number | null; delta_pct: number | null }
  peak_mib: { base: number | null; target: number | null; delta_mib: number | null; delta_pct: number | null }
  by_threads: {
    threads: number
    base_prefill_tps: number | null
    target_prefill_tps: number | null
    prefill_delta_pct: number | null
    base_decode_tps: number | null
    target_decode_tps: number | null
    decode_delta_pct: number | null
  }[]
  condition_diffs: { field: string; base: unknown; target: unknown }[]
}
export type CpuWorkload = {
  prompt: number
  generation: number
  depth: number
  batch: number
  ubatch: number | null
}
export type Experiment = {
  workload?: CpuWorkload
  id: string
  status: string
  started: string
  ended: string | null
  model: string
  model_bytes: number
  threads: number[]
  repeats: number
  peak_mib: number | null
  error: string | null
  summary: Summary[]
  backend: {
    build_number?: number
    build_commit?: string
    model_type?: string
    backends?: string
    n_batch?: number
    n_ubatch?: number
  }
}
export type Detail = Experiment & {
  environment: Hardware
  samples: {
    threads: number
    sample: number
    phase: Phase
    tokens_per_s: number
    process_peak_mib: number | null
    run: string
  }[]
  runs: { id: string; argv: string[]; status: string; error?: string; exit_code: number | null }[]
}
export type Job = {
  partial?: boolean
  code?: string
  progress?: string
  id: string
  status: string
  model: string
  threads: number[]
  repeats: number
  done: number
  total: number
  error: string | null
  folder: string | null
  current_threads: number | null
}
export type LeaderboardEntry = {
  id: string
  schema: number
  source: 'local' | 'imported' | 'reference'
  published_at: string
  source_type: 'fit' | 'e001' | 'tuning' | 'external'
  source_id: string
  hardware: {
    device_type: 'cpu' | 'gpu'
    device_name: string
    cpu: string
    cpu_cores: number | null
    cpu_threads: number | null
    gpu: string | null
    vram_gib: number | null
    ram_gib: number | null
    memory_bw_gbs: number | null
    os_family: string
  }
  backend: {
    framework: string
    backend_name: string
    engine_version: string | null
  }
  model: {
    name: string
    quant: string
    bits_per_weight: number | null
    params_b: number | null
    weight_mib: number | null
    sha256_prefix: string | null
  }
  workload: {
    prompt: number
    generation: number
    depth?: number
    ubatch?: number | null
    threads: number | null
    batch: number | null
    kv_cache: string
    gpu_layers: number
  }
  metrics: {
    prefill_tps: number | null
    decode_tps: number
    peak_ram_mib: number | null
    peak_vram_mib: number | null
    repeats: number
  }
  price_cny: number | null
}
export type QuantMeta = {
  bpw: number
  ppl_delta_pct: number
  quality_score: number
  tier: string
}
export type LeaderboardPayload = {
  schema: number
  entries: LeaderboardEntry[]
  counts: { local: number; imported: number; reference: number }
  quant_meta: Record<string, QuantMeta>
  default_prices_cny: Record<string, number>
  remote_configured: boolean
}
export type PresetCandidate = {
  id: string
  name: string
  quant: string
  params_b: number
  bits_per_weight: number
  n_layers: number
  head_count_kv: number
  head_dim: number
  context_limit: number
  size_mib: number
  role: string
  tier: string
  filename: string
  summary: string
  estimate: {
    weights_mib: number
    kv_mib: number
    ram_mib: number
    vram_mib: number
  }
  fits: boolean
  fit_status: 'recommended' | 'likely' | 'tight'
  utilization_pct: number | null
  reason: string
  badge: string | null
  downloaded: boolean
  local_path: string | null
  download_url: string | null
}
export type RecommendationPlan = {
  hardware_profile: {
    tier_id: string
    tier_label: string
    mode: 'gpu' | 'cpu'
    device: string
    device_name: string
    cpu: string
    logical_threads: number
    physical_cores: number | null
    ram_total_mib: number | null
    ram_available_mib: number | null
    vram_total_mib: number | null
    vram_free_mib: number | null
    gpus: string[]
    devices: { id: string; name: string; total_mib: number | null; free_mib: number | null }[]
    bench_path: string | null
    backend_ready: boolean
    backend_action: string | null
    os: string
  }
  recommended_workload: {
    device: string
    prompt: number
    generation: number
    threads: number
    repeats: number
    timeout: number
    gpu_layers: number
    batch: number
    ubatch?: number | null
    kv_cache: string
  }
  primary: PresetCandidate | null
  smoke: PresetCandidate | null
  candidates: PresetCandidate[]
}
export type DownloadTask = {
  preset_id: string
  name?: string
  quant?: string
  filename: string
  status: string
  cached: boolean
  mirror: string
  bytes_done: number
  bytes_total: number | null
  pct: number | null
  speed_mbps: number
  eta_s: number | null
  path: string | null
  error: string | null
}
export type AutopilotResultRow = {
  name: string
  quant: string | null
  status: string
  stage: string | null
  actual_device: string | null
  verified: boolean
  prefill_tps: number | null
  decode_tps: number | null
  peak_ram_mib: number | null
  peak_vram_mib: number | null
  error: string | null
}
export type AutopilotRecord = {
  schema: number
  id: string
  started: string
  ended: string | null
  status: string
  stage: string
  hardware_profile: RecommendationPlan['hardware_profile']
  workload: RecommendationPlan['recommended_workload']
  selected_presets: {
    id: string
    name: string
    quant: string
    filename: string
    size_mib: number | null
    downloaded: boolean
    local_path: string | null
  }[]
  downloads: DownloadTask[]
  fit_id: string | null
  profile_id: string | null
  published_ids: string[]
  results: AutopilotResultRow[]
  error: string | null
}
export type AutopilotSummary = {
  id: string
  status: string
  stage: string | null
  started: string
  ended: string | null
  device: string | null
  tier_label: string | null
  models: string[]
  fit_id: string | null
  results: AutopilotResultRow[]
  error: string | null
}
export const benchmarkNames: Record<string, string> = {
  E001: 'CPU 线程扩展', E002: 'GPU 标准推理', E003: 'GPU 卸载层数',
  E004: 'Batch 扫描', E005: '上下文长度', E006: '多用户并发', E007: '多卡扩展',
}
export type CenterRecord = {
  id: string
  code: string
  status: string
  started: string
  ended: string | null
  model: string
  model_bytes: number
  device: string
  threads: number
  prefill: number | null
  decode: number | null
  peak_mib: number | null
  error: string | null
  partial: boolean
}
export type State = {
  benchmarks?: CenterRecord[]
  profiling?: boolean
  tuning?: string | null
  fitting?: string | null
  autopiloting?: string | null
  downloading?: string[]
  models: { path: string; bytes: number }[]
  history: Experiment[]
  jobs: Job[]
  bench: string | null
}
export const phases: Phase[] = ['prefill', 'decode']
export const labels = { prefill: '输入处理', decode: '文本生成' }
export const states: Record<string, string> = {
  running: '运行中',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
  queued: '排队中',
  cancelling: '取消中',
}
export const active = (s: string) => ['queued', 'running', 'cancelling'].includes(s)
export const file = (path: string) => path.split(/[\\/]/).pop() || path
export const modelName = (path: string) =>
  file(path)
    .replace(/\.gguf$/i, '')
    .replace(/^qwen/i, 'Qwen')
    .replace(/-instruct/i, '-Instruct')
    .replace(/-q([0-9]_.*)$/i, (_, q) => ' · Q' + q.toUpperCase())
    .replace(/(\d)b-/i, '$1B-')
export const date = (s: string) => new Date(s).toLocaleString('sv-SE').slice(0, 16)
export const gib = (v: number | null) => (v ? +(v / 2 ** 30).toFixed(1) + ' GiB' : '未知')
export const size = (v: number | null) =>
  v ? (v >= 2 ** 30 ? gib(v) : (v / 2 ** 20).toFixed(1) + ' MiB') : '未知'
export const paramsFmt = (n?: number | null) =>
  !n ? '—' : n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : (n / 1e6).toFixed(1) + 'M'
export const cacheFmt = (bytes: number) =>
  bytes >= 2 ** 20 ? +(bytes / 2 ** 20).toFixed(2) + ' MiB' : +(bytes / 1024).toFixed(0) + ' KiB'
export const kibFmt = (kib: number) =>
  kib >= 1024 ? +(kib / 1024).toFixed(kib % 1024 === 0 ? 0 : 1) + ' MiB' : kib + ' KiB'
export const speed = (row?: Summary) => row?.median_tokens_per_s.toFixed(2) ?? '—'
export const best = (e: Experiment, p: Phase) =>
  e.status === 'completed'
    ? e.summary
        .filter((s) => s.complete && s.phase === p)
        .sort((a, b) => b.median_tokens_per_s - a.median_tokens_per_s)[0]
    : undefined

export async function api<T>(url: string, body?: object): Promise<T> {
  const response = await fetch(
    '/api/' + url,
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-InferLab': '1' },
          body: JSON.stringify(body),
        },
  )
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    throw new Error(typeof error.detail === 'string' ? error.detail : '请求失败，请检查参数和本地服务')
  }
  return response.json()
}
