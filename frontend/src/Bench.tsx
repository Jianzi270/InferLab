import { useEffect, useState } from 'react'
import { Box, FilePlus2, FolderOpen, MemoryStick, Play, Square, SlidersHorizontal, Clock3 } from 'lucide-react'
import { active, api, benchmarkNames, modelName, paramsFmt, size, states, type CpuWorkload, type GgufInfo, type State, type Job } from './api'
import { useBenchmarkWorkload } from './BenchmarkWorkload'
import { MetricHelp } from './MetricDocs'

export function AddModel({ select }: { select: (path: string) => void }) {
  const [path, set] = useState('')
  const [error, fail] = useState('')
  const [busy, wait] = useState(false)
  async function add(browse: boolean) {
    fail('')
    wait(true)
    try {
      const raw = browse ? (await api<{ path: string }>('picker', {})).path : path
      if (!raw) return
      const data = await api<{ path: string }>('models', { model: raw })
      set('')
      select(data.path)
    } catch (e) {
      fail((e as Error).message)
    } finally {
      wait(false)
    }
  }
  return (
    <>
      <div className="row addpath">
        <input
          aria-label="GGUF 文件路径"
          value={path}
          onChange={(e) => set(e.target.value)}
          placeholder="粘贴本机 GGUF 文件路径"
        />
        <button disabled={busy} onClick={() => add(!path.trim())}>
          {path.trim() ? <FilePlus2 size={16} /> : <FolderOpen size={16} />}
          {busy ? '请稍候' : path.trim() ? '添加' : '浏览'}
        </button>
      </div>
      {error && <div className="error">{error}</div>}
    </>
  )
}

export function Library({ data, select }: { data: State; select: (model: string) => void }) {
  const [meta, setMeta] = useState<Record<string, GgufInfo>>({})
  useEffect(() => {
    let live = true
    data.models.forEach((m) => {
      if (meta[m.path]) return
      api<GgufInfo>('models/inspect?path=' + encodeURIComponent(m.path))
        .then((info) => {
          if (live) setMeta((prev) => ({ ...prev, [m.path]: info }))
        })
        .catch(() => {})
    })
    return () => {
      live = false
    }
  }, [data.models.map((m) => m.path).join('|')])

  return (
    <>
      <div className="card pad">
        <h2>添加本地模型</h2>
        <AddModel select={select} />
      </div>
      <h2 className="section-title">可用模型 · {data.models.length}</h2>
      {data.models.map((m) => {
        const info = meta[m.path]
        return (
          <div key={m.path} className="card pad model row space">
            <div className="row">
              <div className="tile">
                <Box />
              </div>
              <div>
                <h3>{modelName(m.path)}</h3>
                <p>
                  {size(m.bytes)} · {info?.quant_type || 'GGUF'}
                  {info?.architecture ? ` · ${info.architecture}` : ''}
                  {info?.active_params ? ` · ${paramsFmt(info.active_params)} 活跃参数` : ''}
                  {info?.n_layers ? ` · ${info.n_layers} 层` : ''}
                  {info?.context_length ? ` · ${Math.round(info.context_length / 1024)}K 上下文` : ''}
                  {info?.bits_per_weight ? ` · ${info.bits_per_weight} bpw` : ''}
                </p>
                <small>{m.path}</small>
              </div>
            </div>
            <div className="row wrap">
              <a className="btn" href={'#profiler/memory/' + encodeURIComponent(m.path)}>
                <MemoryStick size={15} />内存占用
              </a>
              <button onClick={() => select(m.path)}>
                <Play size={15} />
                测试模型
              </button>
            </div>
          </div>
        )
      })}
    </>
  )
}

export type Preset = { model: string; threads: number[]; repeats: number; workload?: CpuWorkload }

export function Bench({
  preset,
  data,
  max,
  added,
  submitted,
}: {
  preset: Preset
  data: State
  max: number
  added: () => void
  submitted: () => void
}) {
  const [model, select] = useState(preset.model)
  const [threads, setThreads] = useState(preset.threads)
  const workload = useBenchmarkWorkload('E001', { ...preset.workload, repeats: preset.repeats })
  const [error, fail] = useState('')
  const [busy, wait] = useState(false)
  const total = threads.length * workload.repeats
  const chosen = data.models.find((m) => m.path === model)
  function toggle(n: number) {
    setThreads(threads.includes(n) ? threads.filter((t) => t !== n) : [...threads, n].sort((a, b) => a - b))
  }
  async function start() {
    fail('')
    wait(true)
    try {
      await api('jobs', { model, threads, ...workload.payload })
      submitted()
    } catch (e) {
      fail((e as Error).message)
    } finally {
      wait(false)
    }
  }
  return (
    <section className="bench-grid suite-config">
      <div className="card pad form">
        <h2 className="row">
          <SlidersHorizontal size={19} />
          实验配置
        </h2>
        <label>GGUF 模型</label>
        <select aria-label="GGUF 模型" value={model} onChange={(e) => select(e.target.value)}>
          <option value="">请选择本地模型</option>
          {model && !chosen && <option value={model}>{modelName(model)} · 历史路径</option>}
          {data.models.map((m) => (
            <option key={m.path} value={m.path}>
              {modelName(m.path)} · {size(m.bytes)}
            </option>
          ))}
        </select>
        <AddModel
          select={(p) => {
            select(p)
            added()
          }}
        />
        {model && <small className="path">{model}</small>}
        <div className="row space">
          <label>CPU 线程数</label>
          <button className="link" onClick={() => setThreads([1, 2, 4, 8].filter((n) => n <= max))}>
            恢复默认
          </button>
        </div>
        <div className="thread-grid">
          {Array.from({ length: max }, (_, i) => i + 1).map((n) => (
            <button
              key={n}
              aria-label={n + ' 线程'}
              aria-pressed={threads.includes(n)}
              onClick={() => toggle(n)}
            >
              {n}
            </button>
          ))}
        </div>
        {threads.some((n) => n > max) && <div className="error">原实验超出本机线程数，请恢复默认。</div>}
        {workload.controls()}
      </div>
      <div className="card pad preview">
        <div className="row space">
          <h2 className="row">
            测试计划
            <MetricHelp id="e001_e007_protocol" label="E001 测试说明" />
          </h2>
        </div>
        <dl>
          <dt>推理后端</dt>
          <dd>llama.cpp · CPU</dd>
          {workload.preview}
          <dt>配置数量</dt>
          <dd>{threads.length} 组</dd>
          <dt>合计测量</dt>
          <dd>{workload.warning ? '—' : total + ' 次'}</dd>
        </dl>
        {!threads.includes(1) && <small>未含 1 线程，不计算加速比</small>}
        {!data.bench && <div className="error">未找到 llama-bench，请先配置后端。</div>}
        {(workload.warning || error) && <div className="error" role="alert">{workload.warning || error}</div>}
        <button
          className="primary"
          disabled={
            busy ||
            !!data.fitting ||
            !!data.profiling ||
            !!data.tuning ||
            !!data.autopiloting ||
            !model ||
            !data.bench ||
            !threads.length ||
            threads.some((t) => t > max) ||
            !!workload.warning
          }
          onClick={start}
        >
          <Play size={17} fill="currentColor" />
          {data.jobs.some((j) => active(j.status)) ? '加入队列' : '开始测试'}
        </button>
      </div>
    </section>
  )
}

export function Queue({
  jobs,
  open,
  refresh,
}: {
  jobs: Job[]
  open: (id: string) => void
  refresh: () => void
}) {
  const [error, fail] = useState('')
  const [pending, setPending] = useState<string[]>([])
  async function cancel(id: string) {
    fail('')
    setPending((ids) => [...ids, id])
    try {
      await api('jobs/' + encodeURIComponent(id) + '/cancel', {})
      refresh()
    } catch (e) {
      fail((e as Error).message)
    } finally {
      setPending((ids) => ids.filter((value) => value !== id))
    }
  }
  return (
    <>
      {error && <div className="error">{error}</div>}
      {jobs.length === 0 && (
        <div className="card empty">本次启动后还没有提交任务。此前的实验请在历史记录中查看。</div>
      )}
      {[...jobs].reverse().map((j) => {
        const code = j.code || 'E001'
        const repeated = code === 'E001' || code === 'E002'
        const cancelling = j.status === 'cancelling' || pending.includes(j.id)
        const partial = j.status === 'completed' && j.partial
        const progress = j.status === 'running' || partial
          ? j.progress || (j.current_threads ? '正在测试 ' + j.current_threads + ' 线程' : '')
          : ''
        return (
          <div className="card pad task" key={j.id}>
            <div className="row space wrap">
              <h3>{modelName(j.model)}</h3>
              <span className={'tag ' + (partial ? 'partial' : j.status)}>
                {partial ? '部分完成' : states[j.status]}
              </span>
            </div>
            <p>
              <strong>{code} · {benchmarkNames[code]}</strong>
              {j.threads.length > 0 && ' · ' + j.threads.join(' / ') + ' 线程'}
              {repeated && ' · 每组 ' + j.repeats + ' 次'}
            </p>
            <progress aria-label={code + ' 测试进度'} value={j.done} max={j.total} />
            <div className="row space wrap">
              <span className="row">
                <Clock3 size={16} />
                {j.done} / {j.total} {repeated ? '次' : '档'}
                {progress && ' · ' + progress}
              </span>
              {active(j.status) ? (
                <button onClick={() => cancel(j.id)} disabled={cancelling}>
                  <Square size={14} />
                  {cancelling ? '正在取消' : '取消任务'}
                </button>
              ) : (
                j.folder && <button onClick={() => open(j.folder!)}>查看记录</button>
              )}
            </div>
            {j.error && <div className="error">{j.error}</div>}
          </div>
        )
      })}
    </>
  )
}
