import { useEffect, useState } from 'react'
import { Box, FilePlus2, FolderOpen, Play, Square, SlidersHorizontal, Clock3 } from 'lucide-react'
import { active, api, modelName, paramsFmt, size, states, type GgufInfo, type State, type Job } from './api'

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
        <p>可直接读取磁盘上的文件，也可以把 GGUF 放进仓库的 models 目录。只记录文件路径。</p>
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
            <button onClick={() => select(m.path)}>
              <Play size={15} />
              测试模型
            </button>
          </div>
        )
      })}
    </>
  )
}

export type Preset = { model: string; threads: number[]; repeats: number }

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
  const [repeats, repeat] = useState(preset.repeats)
  const [error, fail] = useState('')
  const [busy, wait] = useState(false)
  const total = threads.length * repeats
  const chosen = data.models.find((m) => m.path === model)
  function toggle(n: number) {
    setThreads(threads.includes(n) ? threads.filter((t) => t !== n) : [...threads, n].sort((a, b) => a - b))
  }
  async function start() {
    fail('')
    wait(true)
    try {
      await api('jobs', { model, threads, repeats })
      submitted()
    } catch (e) {
      fail((e as Error).message)
    } finally {
      wait(false)
    }
  }
  return (
    <section className="bench-grid">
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
        <label htmlFor="repeats">每组测量次数</label>
        <div className="row wrap">
          <input
            id="repeats"
            type="number"
            min={1}
            max={50}
            step={1}
            value={repeats || ''}
            onChange={(e) => repeat(Number(e.target.value))}
          />
          <small>建议测 5 次取中位数，快速检查可设为 1 次。</small>
        </div>
      </div>
      <div className="card pad preview">
        <h2>测试计划</h2>
        <dl>
          <dt>推理后端</dt>
          <dd>llama.cpp · CPU</dd>
          <dt>输入处理</dt>
          <dd>512 tokens</dd>
          <dt>独立生成</dt>
          <dd>128 tokens</dd>
          <dt>批大小</dt>
          <dd>2048</dd>
          <dt>配置数量</dt>
          <dd>{threads.length} 组</dd>
          <dt>合计测量</dt>
          <dd>{total} 次</dd>
        </dl>
        <p>每次先预热，再分别测量输入和生成。任务按顺序执行，避免同时占用 CPU。</p>
        {!threads.includes(1) && <p>未选择单线程，本次不计算加速比。</p>}
        {!data.bench && <div className="error">未找到 llama-bench，请先配置后端。</div>}
        {error && <div className="error">{error}</div>}
        <button
          className="primary"
          disabled={
            busy ||
            !!data.fitting ||
            !!data.autopiloting ||
            !model ||
            !data.bench ||
            !threads.length ||
            threads.some((t) => t > max) ||
            !Number.isInteger(repeats) ||
            repeats < 1 ||
            repeats > 50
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
  async function cancel(id: string) {
    fail('')
    try {
      await api('jobs/' + id + '/cancel', {})
      refresh()
    } catch (e) {
      fail((e as Error).message)
    }
  }
  return (
    <>
      {error && <div className="error">{error}</div>}
      {jobs.length === 0 && (
        <div className="card empty">本次启动后还没有提交任务。此前的实验请在历史记录中查看。</div>
      )}
      {[...jobs].reverse().map((j) => (
        <div className="card pad task" key={j.id}>
          <div className="row space wrap">
            <h3>{modelName(j.model)}</h3>
            <span className={'tag ' + j.status}>{states[j.status]}</span>
          </div>
          <p>
            {j.threads.join(' / ')} 线程 · 每组 {j.repeats} 次
          </p>
          <progress value={j.done} max={j.total} />
          <div className="row space wrap">
            <span className="row">
              <Clock3 size={16} />
              {j.done} / {j.total} 次{' '}
              {j.current_threads ? ' · 正在测试 ' + j.current_threads + ' 线程' : ''}
            </span>
            {active(j.status) ? (
              <button onClick={() => cancel(j.id)} disabled={j.status === 'cancelling'}>
                <Square size={14} />
                取消任务
              </button>
            ) : (
              j.folder && <button onClick={() => open(j.folder!)}>查看记录</button>
            )}
          </div>
          {j.error && <div className="error">{j.error}</div>}
        </div>
      ))}
    </>
  )
}
