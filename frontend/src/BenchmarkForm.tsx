import { useState } from 'react'
import { Play, SlidersHorizontal } from 'lucide-react'
import { active, api, modelName, size, type State } from './api'
import { AddModel } from './Bench'
import { useBenchmarkWorkload } from './BenchmarkWorkload'
import { MetricHelp } from './MetricDocs'
import type { GpuDevice, GpuRun } from './gpuApi'

export const tests = {
  E002: {
    kind: 'standard',
    levels: '',
    title: '',
    placeholder: '',
  },
  E003: {
    kind: 'hybrid',
    levels: '0, 8, 16, 999',
    title: 'GPU 卸载层数',
    placeholder: '0, 8, 16, 999',
  },
  E004: {
    kind: 'single',
    levels: '32, 64, 128, 256, 512',
    title: 'Batch 大小',
    placeholder: '32, 64, 128, 256, 512',
  },
  E005: {
    kind: 'context',
    levels: '512, 2048, 8192',
    title: '预填上下文档位（Token）',
    placeholder: '512, 2048, 8192',
  },
  E006: {
    kind: 'load',
    levels: '1, 2, 4',
    title: '并发请求数',
    placeholder: '1, 2, 4',
  },
  E007: {
    kind: 'multi',
    levels: '',
    title: '',
    placeholder: '',
  },
} as const
export type TestCode = keyof typeof tests

function previousLevels(r?: GpuRun) {
  if (!r) return
  if (r.config?.levels?.length) return r.config.levels.join(', ')
  if (!r.rows.length) return
  return r.rows
    .map((row) =>
      r.kind === 'load'
        ? row.concurrency
        : r.kind === 'hybrid'
          ? row.layers
          : r.kind === 'context'
            ? row.context_tokens
            : row.batch,
    )
    .join(', ')
}

export function BenchmarkForm({
  code,
  data,
  devices,
  initialDevice,
  initialModel,
  max,
  previous,
  added,
  submitted,
  blocked,
  compact = false,
}: {
  code: TestCode
  data: State
  devices: GpuDevice[]
  initialDevice?: string
  initialModel?: string
  max: number
  previous?: GpuRun
  added: () => void
  submitted: () => void
  blocked?: boolean
  compact?: boolean
}) {
  const spec = tests[code]
  const standard = code === 'E002',
    context = code === 'E005',
    load = code === 'E006',
    scan = code === 'E004',
    multi = code === 'E007'
  const [model, select] = useState(previous?.model || initialModel || data.models[0]?.path || '')
  const [uuid, choose] = useState(previous?.uuid ?? initialDevice ?? devices[0]?.uuid ?? '')
  const [extra, setExtra] = useState<string[]>(() =>
    previous?.config?.uuids?.length
      ? previous.config.uuids.slice(1)
      : devices.filter((d) => d.uuid !== (previous?.uuid ?? initialDevice ?? devices[0]?.uuid)).map((d) => d.uuid),
  )
  const [levels, setLevels] = useState<string>(previousLevels(previous) ?? spec.levels)
  const [threads, setThreads] = useState(previous?.threads ?? Math.min(4, max))
  const [busy, wait] = useState(false)
  const [error, fail] = useState('')
  const values =
    standard || multi
      ? []
      : levels
          .trim()
          .split(/[\s,，]+/)
          .map((x) => (/^\d+$/.test(x) ? Number(x) : NaN))
  const min = scan || context ? 32 : load ? 1 : 0
  const upper = scan ? 8192 : context ? 131072 : load ? 32 : 999
  const invalid =
    !standard &&
    !multi &&
    (values.length > 12 ||
      new Set(values).size !== values.length ||
      values.some((v) => !Number.isInteger(v) || v < min || v > upper) ||
      (code === 'E003' && !values.some(Boolean)))
  const workload = useBenchmarkWorkload(code, {
    ...previous?.config,
    batch: previous?.config?.batch ?? previous?.rows[0]?.batch,
    prompt: previous?.config?.prompt ?? previous?.prompt_tokens,
    generation: previous?.config?.generation ?? previous?.generated_tokens,
    repeats: previous?.config?.repeats ?? previous?.repeats,
  }, invalid ? [] : values)
  const pending = data.jobs.some((j) => active(j.status))
  const cpu = context && !uuid
  const device = devices.find((d) => d.uuid === uuid)
  const selectedUuids = multi
    ? [uuid, ...extra.filter((u) => u !== uuid && devices.some((d) => d.uuid === u))].filter(Boolean)
    : cpu
      ? []
      : [uuid]
  const locked = blocked || data.tuning || data.autopiloting || data.profiling || data.fitting
  const warning = !data.bench
    ? '未找到 llama-bench，请配置推理后端。'
    : !device && !cpu
      ? '请选择在线的 NVIDIA 显卡。'
      : multi && selectedUuids.length < 2
        ? '多卡扩展需要至少两张在线 NVIDIA 显卡。'
        : !model || !data.models.some((m) => m.path === model)
          ? '请选择模型库中的 GGUF 文件。'
          : locked
            ? '请等待当前调优、自检、适配或硬件微基准结束。'
            : !Number.isInteger(threads) || threads < 1 || threads > max
              ? '线程数应为 1–' + max + ' 之间的整数。'
              : invalid
                ? '请输入 1–12 个不重复整数（' +
                  min +
                  '–' +
                  upper +
                  '）' +
                  (code === 'E003' ? '，且至少含一个非零层数。' : '。')
                : workload.warning
  async function submit() {
    if (warning || busy) return
    wait(true)
    fail('')
    try {
      await api('benchmarks', {
        kind: spec.kind,
        model,
        threads,
        levels: values,
        ...workload.payload,
        uuids: selectedUuids,
      })
      submitted()
    } catch (e) {
      fail((e as Error).message)
    } finally {
      wait(false)
    }
  }
  return (
    <div className={'bench-grid suite-config' + (compact ? ' compact' : '')}>
      <section className="card pad form">
        <h2 className="row">
          <SlidersHorizontal size={18} />
          实验配置
        </h2>
        <label htmlFor="suite-model">GGUF 模型</label>
        <select id="suite-model" value={model} onChange={(e) => select(e.target.value)}>
          <option value="">请选择本地模型</option>
          {model && !data.models.some((m) => m.path === model) && (
            <option value={model}>{modelName(model)} · 历史路径</option>
          )}
          {data.models.map((m) => (
            <option key={m.path} value={m.path} title={m.path}>
              {modelName(m.path)} · {size(m.bytes)}
            </option>
          ))}
        </select>
        {!compact && (
          <AddModel
            select={(m) => {
              select(m)
              added()
            }}
          />
        )}
        {model && <small className="path">{model}</small>}
        <label htmlFor="suite-device">{multi ? '主显卡' : '推理设备'}</label>
        <select id="suite-device" value={uuid} onChange={(e) => choose(e.target.value)}>
          {context ? (
            <option value="">CPU · 仅使用处理器</option>
          ) : (
            !uuid && <option value="">请选择显卡</option>
          )}
          {uuid && !device && <option value={uuid}>原设备离线 · {uuid.slice(-6)}</option>}
          {devices.map((d) => (
            <option key={d.uuid} value={d.uuid}>
              {d.index} · {d.name}
            </option>
          ))}
        </select>
        {multi && (
          <div className="row wrap">
            {devices
              .filter((d) => d.uuid !== uuid)
              .map((d) => (
                <label key={d.uuid} className="row">
                  <input
                    type="checkbox"
                    checked={extra.includes(d.uuid)}
                    onChange={(e) =>
                      setExtra(e.target.checked ? [...extra, d.uuid] : extra.filter((u) => u !== d.uuid))
                    }
                  />
                  {d.index} · {d.name}
                </label>
              ))}
          </div>
        )}
        {!standard && !multi && (
          <>
            <div className="row space">
              <label htmlFor="suite-levels">{spec.title} <small>用逗号分隔</small></label>
              <button className="link" onClick={() => setLevels(spec.levels)}>
                恢复默认
              </button>
            </div>
            <input
              id="suite-levels"
              value={levels}
              placeholder={spec.placeholder}
              onChange={(e) => setLevels(e.target.value)}
              aria-invalid={invalid}
            />
          </>
        )}
        {workload.controls(
          <div>
            <div className="row"><label htmlFor="suite-threads">CPU 线程数</label></div>
            <input
              type="number"
              id="suite-threads"
              min={1}
              max={max}
              value={threads || ''}
              onChange={(e) => setThreads(+e.target.value)}
            />
          </div>,
        )}
      </section>
      <section className="card pad preview">
        <div className="row space">
          <h2 className="row">
            测试计划
            <MetricHelp id={multi ? 'multi_gpu_scaling' : 'e001_e007_protocol'} label="测试方法说明" />
          </h2>
        </div>
        <dl>
          <dt>运行工具</dt>
          <dd>{load ? 'llama-server' : 'llama-bench'}</dd>
          <dt>模型卸载</dt>
          <dd>
            {cpu ? '纯 CPU' : code === 'E003' ? '按层数扫描' : multi ? `1 → ${selectedUuids.length} 卡全层` : '全层卸载'}
          </dd>
          {workload.preview}
          <dt>CPU 线程数</dt>
          <dd>{threads || '—'}</dd>
          {multi ? (
            <>
              <dt>参与显卡</dt>
              <dd>{selectedUuids.length} 张</dd>
              <dt>扫描档位</dt>
              <dd>{selectedUuids.length} 档</dd>
            </>
          ) : !standard && (
            <>
              <dt>配置数量</dt>
              <dd>{invalid ? '—' : values.length + ' 档'}</dd>
              <dt>{load ? '请求数（不含预热）' : '每档测量'}</dt>
              <dd>{load ? (invalid || workload.warning ? '—' : values.reduce((a, b) => a + b, 0) * workload.repeats) : '1 次'}</dd>
            </>
          )}
        </dl>
        {previous && <small>已载入 {previous.id} 参数</small>}
        {(error || warning) && (
          <div className="error" role="alert">
            {warning || error}
          </div>
        )}
        <button className="primary" disabled={!!warning || busy} onClick={submit}>
          <Play size={16} fill="currentColor" />
          {busy ? '正在提交' : pending ? '加入队列' : '开始测试'}
        </button>
      </section>
    </div>
  )
}
