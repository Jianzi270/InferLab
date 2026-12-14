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
}
export type Experiment = {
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
  backend: { build_number?: number; build_commit?: string; model_type?: string; backends?: string }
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
export type State = {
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
