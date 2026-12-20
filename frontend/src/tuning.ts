import type { GgufInfo } from './api'
export const objectives = { decode: '文本生成', prefill: '输入处理', balanced: '综合速度' }
export const strategies = { screen: '覆盖初筛', bayesian: '贝叶斯优化 (GP)' }
export const caches = { f16: 'FP16', q8_0: 'Q8_0', q4_0: 'Q4_0' }
export const statuses: Record<string, string> = {
  running: '运行中',
  cancelling: '取消中',
  completed: '已完成',
  failed: '失败',
  cancelled: '已取消',
  no_match: '无可用结果',
  interrupted: '已中断',
}
export type KV = keyof typeof caches
export type Strategy = keyof typeof strategies
export type Settings = {
  models: string[]
  threads: number[]
  batches: number[]
  gpu_layers: number[]
  caches: KV[]
  objective: keyof typeof objectives
  strategy?: Strategy
  budget: number
  repeats: number
  prompt?: number
  generation?: number
  depth?: number
  ubatch?: number | null
  max_rss_mib: number | null
  min_prefill: number | null
  min_decode: number | null
}
export type Config = { threads: number; model: string; batch: number; gpu_layers: number; kv_cache: KV }
export type Metric = {
  prefill: number
  decode: number
  peak_mib: number | null
  eligible: boolean
  reason: string | null
  score: number
  low: number
  high: number
}
export type Sample = {
  id: string
  stage: string
  status: string
  argv: string[]
  error: string | null
  prefill: number | null
  decode: number | null
  peak_mib: number | null
}
export type Surrogate = {
  engine: string
  predicted: number | null
  std: number | null
  ei: number | null
}
export type Candidate = {
  id: string
  config: Config
  samples: Sample[]
  screen: Metric | null
  validation: Metric | null
  surrogate?: Surrogate | null
}
export type Brief = {
  id: string
  status: string
  started: string
  done: number
  total: number
  strategy?: Strategy
  result: { winner: string; ranking: string[]; gain_pct: number | null; overlaps: string[] } | null
}
export type Search = Brief & {
  stage: string
  space: number
  settings: Settings
  surrogate_engine?: string
  models: Record<string, GgufInfo>
  candidates: Candidate[]
  current: string | null
  repeat: number
  error: string | null
}
export const fmt = (v?: number | null) => (v == null ? '—' : v.toFixed(2))
