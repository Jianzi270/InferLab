import type { Detail, Summary } from './api'
import type { GpuRow, GpuRun } from './gpuApi'

export const metricLabels = {
  prefill: ['输入处理 · Prefill', 'tok/s', true],
  decode: ['文本生成 · Decode', 'tok/s', true],
  throughput: ['并发总吞吐', 'tok/s', true],
  ttft: ['首 Token 延迟', 'ms', false],
  p95: ['请求耗时 P95', 'ms', false],
  p99: ['请求耗时 P99', 'ms', false],
  vram: ['整卡显存峰值', 'MiB', false],
  power: ['平均功耗', 'W', false],
  memory: ['进程内存峰值', 'MiB', false],
} as const
export type Metric = keyof typeof metricLabels
export type Reading = { value: number; range?: [number, number] }

export const fieldLabels = {
  code: '测试项目',
  model: '模型文件',
  bytes: '文件大小（字节）',
  kv: 'KV 缓存精度',
  depth: '预填上下文',
  window: '每路上下文窗口',
  prompt: '输入长度',
  generation: '生成长度',
  batch: 'Batch',
  ubatch: '微批',
  threads: 'CPU 线程数',
  concurrency: '并发数',
  offloaded: '实际卸载层数',
  flash: 'Flash Attention 设置',
  device: '推理设备',
  backend: '推理后端',
  build: 'llama.cpp 版本',
  repeats: '测量次数 / 轮数',
  powerPlan: '电源方案',
} as const
export type Field = keyof typeof fieldLabels
export const fields = Object.keys(fieldLabels) as Field[]
export type Point = {
  level: string
  config: Partial<Record<Field, string | number | null>>
  metrics: Partial<Record<Metric, Reading | undefined>>
}
export type ComparisonRun = {
  id: string
  started: string
  model: string
  code: string
  legacy: boolean
  skipped: number
  points: Point[]
}

function valid(n: unknown): n is number {
  return typeof n === 'number' && Number.isFinite(n) && n >= 0
}

function reading(value?: number | null, min?: number, max?: number): Reading | undefined {
  if (!valid(value)) return
  if (valid(min) && valid(max) && min <= value && value <= max) return { value, range: [min, max] }
  return { value }
}

// Keep the report's aggregate (peak VRAM, time-weighted power), even when
// individual measurements are available. They only supply the whiskers.
function telemetry(value: number | null, samples: (number | null)[]) {
  const measured = samples.filter(valid)
  return measured.length > 1
    ? reading(value, Math.min(...measured), Math.max(...measured))
    : reading(value)
}

function rate(s: Summary) {
  return s.count > 1
    ? reading(s.median_tokens_per_s, s.min_tokens_per_s, s.max_tokens_per_s)
    : reading(s.median_tokens_per_s)
}

function build(b?: { build_number?: number; build_commit?: string }) {
  return [b?.build_number && 'b' + b.build_number, b?.build_commit].filter(Boolean).join(' · ') || undefined
}

function cpuPoints(run: Detail): Point[] {
  const w = run.workload
  const batch = run.backend.n_batch ?? w?.batch ?? 2048
  return run.threads.flatMap((threads) => {
    const group = run.summary.filter((s) => s.threads === threads && s.complete)
    const pp = group.find((s) => s.phase === 'prefill')
    const tg = group.find((s) => s.phase === 'decode')
    if (!pp || !tg || !(tg.median_tokens_per_s > 0)) return []
    const peaks = run.samples.filter((s) => s.threads === threads && s.phase === 'decode')
      .map((s) => s.process_peak_mib).filter(valid)
    return [{
      level: threads + ' 线程',
      config: {
        code: 'E001', model: run.model, bytes: run.model_bytes,
        threads, batch, ubatch: run.backend.n_ubatch ?? w?.ubatch ?? Math.min(batch, 512),
        prompt: w?.prompt ?? 512, generation: w?.generation ?? 128, depth: w?.depth ?? 0,
        device: run.environment.cpu || 'CPU', backend: 'CPU', build: build(run.backend),
        powerPlan: run.environment.power_plan, repeats: run.repeats,
      },
      metrics: {
        prefill: rate(pp), decode: rate(tg),
        memory: peaks.length ? telemetry(Math.max(...peaks), peaks) : undefined,
      },
    }]
  })
}

function levelName(run: GpuRun, row: GpuRow) {
  switch (run.kind) {
    case 'hybrid': return row.layers === 999 ? '全部卸载' : '卸载 ' + row.layers + ' 层'
    case 'single': return 'Batch ' + row.batch
    case 'multi': return row.devices.length + ' 张卡'
    case 'context': return '预填 ' + row.context_tokens
    case 'load': return row.concurrency + ' 并发'
    case 'standard': return ''
  }
}

function gpuPoint(run: GpuRun, row: GpuRow): Point {
  const c = run.config
  const b = row.backend
  const load = run.kind === 'load'
  const context = run.kind === 'context'
  const samples = run.kind === 'standard' ? run.samples?.filter((s) => !s.error) ?? [] : []
  const batch = row.batch ?? c?.batch ?? 512
  const repeats = c?.repeats ?? run.repeats ?? (load ? 3 : samples.length || 1)
  const gpu = row.layers !== 0 && !!run.uuid
  const ids = row.devices?.length ? row.devices : [run.uuid]
  const device = gpu ? ids.map((id) => {
    const name = run.devices?.find((d) => d.uuid === id)?.name ?? run.device_name
    return name + ' · ' + id.slice(-8)
  }).join(' / ') : b?.cpu_info || 'CPU'
  const kv = (b?.type_k || c?.kv_cache || 'f16').toUpperCase()
  const flash = b?.flash_attn
  const metrics: Point['metrics'] = {
    vram: telemetry(row.peak_mib, samples.map((s) => s.peak_mib)),
    power: telemetry(row.avg_power_w, samples.map((s) => s.avg_power_w)),
  }
  if (load) {
    // llama-server reports aggregate throughput across concurrent requests.
    metrics.throughput = reading(row.decode)
    metrics.ttft = reading(row.ttft_ms)
    metrics.p95 = reading(row.p95_ms)
    metrics.p99 = reading(row.p99_ms)
  } else {
    if (!context) metrics.prefill = repeats > 1
      ? reading(row.prefill, row.prefill_min, row.prefill_max) : reading(row.prefill)
    metrics.decode = repeats > 1 ? reading(row.decode, row.decode_min, row.decode_max) : reading(row.decode)
    if (context) metrics.memory = reading(row.process_peak_mib)
  }
  return {
    level: levelName(run, row),
    config: {
      code: run.code, model: run.model, bytes: run.model_bytes,
      kv: kv === 'F16' ? 'FP16' : kv,
      depth: load ? undefined : context ? row.context_tokens : c?.depth ?? 0,
      window: load ? c?.context ?? row.context_tokens ?? 512 : undefined,
      prompt: context ? undefined : load ? c?.prompt ?? '内置短文本' : c?.prompt ?? run.prompt_tokens ?? 512,
      generation: c?.generation ?? (load ? 32 : run.generated_tokens ?? row.generated_tokens ?? 128),
      batch, ubatch: b?.n_ubatch ?? c?.ubatch ?? Math.min(batch, 512),
      threads: run.threads, concurrency: row.concurrency, offloaded: row.offloaded,
      flash: flash === -1 || flash === 'auto' ? '自动' : flash === 1 || flash === 'on' ? '开启'
        : flash === 0 || flash === 'off' ? '关闭' : undefined,
      device, backend: gpu ? b?.backends || run.backend : 'CPU', build: build(b), repeats,
    },
    metrics,
  }
}

export function comparisonRun(run: Detail | GpuRun): ComparisonRun {
  if (run.status !== 'completed') throw new Error('实验尚未完成')
  const cpu = 'summary' in run
  const points = cpu ? cpuPoints(run) : run.rows
    .filter((r) => !r.error && valid(r.decode) && r.decode > 0 && (run.kind !== 'context' || r.verified))
    .map((r) => gpuPoint(run, r))
  if (!points.length) throw new Error('没有通过验证的测量结果')
  return {
    id: run.id, started: run.started, model: run.model,
    code: cpu ? 'E001' : run.code!, legacy: cpu ? !run.workload : run.config?.generation == null,
    skipped: (cpu ? run.threads : run.rows).length - points.length, points,
  }
}

// Keep both phases and telemetry together. Never mix the fastest prefill
// and fastest decode from different scan levels in the same comparison.
export function initialPoints(runs: ComparisonRun[]) {
  const shared = new Map<string, string>()
  for (const code of new Set(runs.map((r) => r.code))) {
    const peers = runs.filter((r) => r.code === code)
    const common = peers[0].points.find((p) => peers.every((r) => r.points.some((q) => q.level === p.level)))
    if (common) shared.set(code, common.level)
  }
  return runs.map((r) => r.points.find((p) => p.level === shared.get(r.code)) ?? r.points[0])
}

export function changes(base: Point, target: Point) {
  return fields.filter((k) => (base.config[k] ?? null) !== (target.config[k] ?? null))
}

export function changePercent(base?: Reading, target?: Reading) {
  return base && base.value > 0 && target ? (target.value / base.value - 1) * 100 : null
}

export function overlaps(base?: Reading, target?: Reading) {
  const a = base?.range, b = target?.range
  return !!a && !!b && a[1] >= b[0] && b[1] >= a[0]
}
