import type { KV } from './tuning'

export type Workload = {
  device: string
  prompt: number
  generation: number
  threads: number
  repeats: number
  timeout: number
  min_decode: number | null
  batch: number
  ubatch: number | null
  kv_cache: KV
}

export type FitConfig = Workload & { models: string[] }

export type Resources = {
  cpu: string
  gpus: string[]
  available_mib: number | null
  total_mib: number | null
  devices: { id: string; name: string; free_mib: number | null; total_mib: number | null }[]
  bench_path: string | null
  logical_threads: number
}

export type Candidate = {
  name: string
  path: string | null
  quant: string | null
  context_limit: number | null
  estimate: {
    status: 'likely' | 'tight' | 'unknown'
    reason: string
    ram_mib: number | null
    vram_mib: number | null
    weights_mib: number | null
    kv_mib: number | null
    notes: string[]
  }
  error: string | null
}

export type Preview = { resources: Resources; candidates: Candidate[] }

export type FitSummary = {
  id: string
  status: string
  started: string
  config: FitConfig
  error: string | null
}

export type Rates = { median: number; min: number; max: number }
export type FitRow = Candidate & {
  status: string
  stage: string
  done: number
  verified: boolean
  actual_device: string | null
  peak_mib: number | null
  vram_peak_mib: number | null
  vram_note: string | null
  backend: {
    build_number?: number
    build_commit?: string
    offloaded_layers?: number
    n_batch?: number
    n_ubatch?: number
    type_k?: string
    type_v?: string
  } | null
  prefill: Rates | null
  decode: Rates | null
  meets_target: boolean | null
  sha256: string | null
}
export type FitReport = FitSummary & { resources: Resources; rows: FitRow[]; machine_id: string }
export type StartProps = { start: (config: FitConfig) => void; disabled: boolean }

export function memory(mib: number | null | undefined) {
  if (mib == null) return '未知'
  if (mib >= 1024) return +(mib / 1024).toFixed(2) + ' GiB'
  return mib > 0 && mib < 0.1 ? '< 0.1 MiB' : +mib.toFixed(1) + ' MiB'
}

export const deviceName = (device: string) => device === 'cpu' ? 'CPU' : device
export const fitUrl = (id: string) => 'fit/' + encodeURIComponent(id)
