import { useState, type ReactNode } from 'react'
import { MetricHelp } from './MetricDocs'
import { caches, type KV } from './tuning'
import type { TestCode } from './BenchmarkForm'

type Setting = 'prompt' | 'generation' | 'depth' | 'context' | 'batch' | 'ubatch' | 'repeats'
type Values = Record<Setting, number | null> & { kv_cache: KV }
type Field = { key: Setting; label: string; min: number; max: number; placeholder?: string }

// Render, validate and submit the same set of fields. A scan supplies its
// variable via levels instead of also sending a conflicting single value.
export function useBenchmarkWorkload(code: 'E001' | TestCode, initial: Partial<Values>, levels: number[] = []) {
  const cpu = code === 'E001'
  const scan = code === 'E004'
  const context = code === 'E005'
  const load = code === 'E006'
  const defaults: Values = {
    prompt: load ? null : 512,
    generation: load ? 32 : 128,
    depth: 0,
    context: 512,
    batch: cpu ? 2048 : 512,
    ubatch: null,
    kv_cache: 'f16',
    repeats: load ? 3 : 5,
  }
  const [values, set] = useState<Values>(() => ({
    prompt: initial.prompt ?? defaults.prompt,
    generation: initial.generation ?? defaults.generation,
    depth: initial.depth ?? defaults.depth,
    context: initial.context ?? defaults.context,
    batch: initial.batch ?? defaults.batch,
    ubatch: initial.ubatch ?? defaults.ubatch,
    kv_cache: initial.kv_cache ?? defaults.kv_cache,
    repeats: initial.repeats ?? defaults.repeats,
  }))
  const { prompt, generation, depth, batch, ubatch, repeats, kv_cache } = values
  const maxMicro = scan ? Math.min(...levels, 8192) : batch || 8192
  const autoMicro = scan ? '自动，最多 512' : '自动 · ' + Math.min(maxMicro, 512)
  const fields: Field[] = []
  if (!context) fields.push({
    key: 'prompt', label: load ? '每请求输入' : '输入长度', min: 1, max: 131072,
    placeholder: load ? '内置短文本' : undefined,
  })
  fields.push({ key: 'generation', label: load ? '每请求输出' : '输出长度', min: 1, max: 32768 })
  if (load) fields.push({ key: 'context', label: '每路上下文窗口', min: 64, max: 131072 })
  else if (!context) fields.push({ key: 'depth', label: '预填上下文', min: 0, max: 131072 })
  if (!scan) fields.push({ key: 'batch', label: 'Batch 大小', min: cpu ? 1 : 32, max: 8192 })
  fields.push({ key: 'ubatch', label: '微批大小', min: 1, max: maxMicro, placeholder: autoMicro })
  if (cpu || code === 'E002' || load) fields.push({
    key: 'repeats', label: cpu ? '每组测量次数' : load ? '每档测量轮数' : '独立测量次数', min: 1, max: cpu ? 50 : 20,
  })

  const invalid = fields.find(({ key, min, max, placeholder }) => {
    const n = values[key]
    return n === null ? !placeholder : !Number.isInteger(n) || n < min || n > max
  })
  const shortWindow = load && (values.context || 0) < (prompt ?? 32) + (generation || 0)
  const warning = invalid
    ? invalid.key === 'ubatch' && scan
      ? '微批大小须为正整数，不能超过最小 Batch 档位。留空可自动适配每档。'
      : invalid.label + '应为 ' + invalid.min + '–' + invalid.max + ' 之间的整数。'
    : shortWindow
      ? '每路上下文窗口至少需要 ' + ((prompt ?? 32) + (generation || 0)) + ' 个 token。'
      : ''
  const payload = {
    ...Object.fromEntries(fields.map(({ key }) => [key, values[key]])),
    ...(!cpu && { kv_cache }),
  }
  const custom = fields.some(({ key }) => values[key] !== defaults[key]) || (!cpu && kv_cache !== defaults.kv_cache)

  const controls = (extra?: ReactNode) => (
    <div className="suite-workload">
      <div className="row space wrap">
        <b>推理参数 <small>长度单位为 token</small></b>
        <button className="link" type="button" disabled={!custom} onClick={() => set(defaults)}>恢复默认参数</button>
      </div>
      <div className="suite-inputs">
        {fields.map(({ key, label, min, max, placeholder }) => (
          <div key={key}>
            <div className="row">
              <label htmlFor={'suite-' + key}>{label}</label>
              {key === 'ubatch' && <MetricHelp id="batch_ubatch" />}
            </div>
            <input id={'suite-' + key} type="number" min={min} max={max} step={1}
              value={values[key] ?? ''} placeholder={placeholder}
              aria-invalid={invalid?.key === key || (key === 'context' && shortWindow)}
              onChange={(e) => set({ ...values, [key]: e.target.value === '' ? null : Number(e.target.value) })} />
          </div>
        ))}
        {extra}
        {!cpu && (
          <div>
            <div className="row">
              <label htmlFor="suite-kv">KV 缓存精度</label>
              <MetricHelp id="kv_cache" />
            </div>
            <select id="suite-kv" value={kv_cache} onChange={(e) => set({ ...values, kv_cache: e.target.value as KV })}>
              {Object.entries(caches).map(([k, name]) => <option key={k} value={k}>{name}</option>)}
            </select>
          </div>
        )}
      </div>
      <p>
        {load ? '输入留空时使用内置短文本，预留 32 个 token。每路窗口需容纳输入和输出。'
          : context ? '每档先填入指定长度的上下文，再单独测量生成速度。'
            : '输入与生成分开计时。两项测试前都会先填入指定长度的上下文，填 0 表示从空上下文开始。'}
        {scan && '微批留空时自动取每档 Batch 和 512 中的较小值。'}
      </p>
    </div>
  )
  const preview = (
    <>
      {!context && <>
        <dt>{load ? '每请求输入' : '输入处理'}</dt>
        <dd>{load && prompt == null ? '内置短文本' : (prompt ?? '—') + ' token'}</dd>
      </>}
      <dt>{context ? '预填后生成' : load ? '每请求生成' : '独立生成'}</dt>
      <dd>{generation ?? '—'} token</dd>
      <dt>{load ? '每路上下文窗口' : '预填上下文'}</dt>
      <dd>{(load ? values.context : context ? levels.join(' / ') || '—' : depth) ?? '—'} token</dd>
      <dt>Batch / 微批</dt>
      <dd>{scan ? '按档位' : batch ?? '—'} / {ubatch ?? (scan ? '自动' : Math.min(maxMicro, 512))}</dd>
      {!cpu && <><dt>KV 缓存</dt><dd>{caches[kv_cache]}</dd></>}
      {(load || code === 'E002') && <>
        <dt>{load ? '每档测量' : '独立测量'}</dt><dd>{repeats ?? '—'} {load ? '轮' : '次'}</dd>
      </>}
    </>
  )
  return { controls, preview, payload, warning, repeats: repeats ?? 0 }
}
