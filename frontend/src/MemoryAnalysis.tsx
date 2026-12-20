import { useEffect, useState } from 'react'
import { ChartPie, MemoryStick } from 'lucide-react'
import { api, date, modelName, type GgufInfo, type State } from './api'
import { MetricHelp } from './MetricDocs'
import { caches, type KV } from './tuning'
import './memory-analysis.css'

const types = {
  model: ['模型权重', '#5852cf'],
  kv: ['KV 缓存', '#009780'],
  rs: ['循环状态', '#da8a20'],
  compute: ['计算缓冲区', '#3284d4'],
  output: ['输出缓冲区', '#ce527e'],
}
type Part = { kind: keyof typeof types; mib: number }
type Allocation = { label: string; context: number; buffers: (Part & { device: string })[] }
type Props = Pick<State, 'models' | 'history' | 'benchmarks'> & { focus?: string }
const MiB = 2 ** 20
const amount = (mib: number) => {
  if (mib >= 1024) return (mib / 1024).toFixed(2) + ' GiB'
  if (mib < 1) return +(mib * 1024).toFixed(1) + ' KiB'
  return +mib.toFixed(2) + ' MiB'
}
const percent = (pct: number) => pct < 0.05 ? '<0.1%' : pct.toFixed(1) + '%'
const sum = (parts: Part[]) => parts.reduce((a, p) => a + p.mib, 0)
const tokensLabel = (n: number) => n % 1024 ? n.toLocaleString() : n / 1024 + 'K'

function Breakdown({ parts, label, note }: { parts: Part[]; label: string; note: string }) {
  const total = sum(parts)
  const context = sum(parts.filter((p) => p.kind !== 'model'))
  const rows = (Object.keys(types) as Part['kind'][]).map((kind) => {
    const mib = sum(parts.filter((p) => p.kind === kind))
    const [name, color] = types[kind]
    return { kind, name, color, mib, pct: 100 * mib / total }
  }).filter((row) => row.mib > 0)
  let end = 0
  const stops = rows.map(({ color, pct }) => {
    const start = end
    end += pct
    return color + ' ' + start + '% ' + end + '%'
  })
  return (
    <section className="card pad mem-panel">
      <h2 className="row"><ChartPie size={18} />占用构成</h2>
      <div className="mem-ring" style={{ background: 'conic-gradient(' + stops.join(',') + ')' }}>
        <div aria-live="polite"><small>{label}</small><strong>{amount(total)}</strong></div>
      </div>
      <div className="mem-list">
        {rows.filter((row) => row.kind === 'model').map(({ name, color, mib, pct }) => (
          <div key={name} title={mib.toLocaleString(undefined, { maximumFractionDigits: 3 }) + ' MiB'}>
            <b><i style={{ background: color }} />{name}</b><b>{amount(mib)}</b><span>{percent(pct)}</span>
          </div>
        ))}
        {context > 0 && (
          <div className="mem-subtotal">
            <b>上下文小计</b><b>{amount(context)}</b><span>{percent(100 * context / total)}</span>
          </div>
        )}
        {rows.filter((row) => row.kind !== 'model').map(({ name, color, mib, pct }) => (
          <div key={name} className="mem-detail" title={mib.toLocaleString(undefined, { maximumFractionDigits: 3 }) + ' MiB'}>
            <span><i style={{ background: color }} />{name}</span>
            <span>{amount(mib)}</span>
            <span>{percent(pct)}</span>
          </div>
        ))}
      </div>
      <p className="mem-foot">{note}</p>
    </section>
  )
}

function Estimate({ info }: { info: GgufInfo }) {
  const limit = info.context_length
  const [input, setInput] = useState(String(Math.min(limit || 4096, 4096)))
  const [kv, setKV] = useState<KV>('f16')
  const context = Number(input)
  const perToken = info.kv_bytes_per_token?.[kv]
  const weights = info.weight_bytes / MiB
  const state = (info.recurrent_bytes || 0) / MiB
  if ((info.split_count || 1) > 1) {
    return <div className="banner">这是分片 GGUF，单个分片无法给出完整权重占比。可切换到实验分配记录。</div>
  }
  if (!perToken || !weights) {
    return <div className="banner">模型权重 {weights ? amount(weights) : '未知'}。{info.kv_bytes_per_token
      ? 'GGUF 缺少可用的权重或 KV 参数，无法估算完整占比。可查看实验分配记录。'
      : '请重新启动 InferLab 服务以读取内存分析数据。'}</div>
  }
  const valid = Number.isSafeInteger(context) && context > 0 && context <= (limit || 2 ** 31 - 1)
  const padded = Math.ceil(context / 256) * 256
  const kvMiB = (n: number) => perToken * Math.ceil(n / 256) * 256 / MiB
  const steps = [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
    .filter((n) => n < (limit || 32768))
  steps.push(limit || 32768)
  if (valid && !steps.includes(context)) steps.push(context)
  steps.sort((a, b) => a - b)
  const max = weights + state + kvMiB(steps[steps.length - 1])
  const parts: Part[] = [{ kind: 'model', mib: weights }, { kind: 'kv', mib: kvMiB(context) }, { kind: 'rs', mib: state }]
  return (
    <>
      <div className="mem-options">
        <label>上下文长度（Token）
          <input type="number" min={1} max={limit || undefined} value={input} aria-invalid={!valid}
            onChange={(e) => setInput(e.target.value)} />
        </label>
        <div>
          <span className="row">KV 缓存精度 <MetricHelp id="kv_cache" /></span>
          <div className="switch">
            {(Object.keys(caches) as KV[]).map((k) => (
              <button key={k} aria-pressed={kv === k} className={kv === k ? 'on' : ''}
                disabled={!info.kv_bytes_per_token?.[k]} onClick={() => setKV(k)}>{caches[k]}</button>
            ))}
          </div>
        </div>
      </div>
      {!valid ? (
        <div className="banner" role="alert">请输入正整数{limit ? '，模型上下文上限为 ' + limit.toLocaleString() + ' 个 token' : '，最大值为 2,147,483,647'}。</div>
      ) : (
        <div className="mem-grid">
          <Breakdown parts={parts} label="单会话估算" note={
            (info.estimated_tensor_sizes ? '权重按张量偏移量估算。' : '权重按 GGUF 全部张量计算。') +
            '不含计算缓冲区、设备副本和运行时开销。'
          } />
          <section className="card pad mem-panel">
            <h2>上下文长度与内存占用</h2>
            <p>每增加 1K 个 token，{caches[kv]} KV 缓存增加 <b>{amount(kvMiB(1024))}</b>。点击下方档位可切换长度。</p>
            <div className="mem-scale">
              <div><span>上下文</span><span /><span>KV 缓存</span><span>总计</span></div>
              {steps.map((n) => {
                const size = kvMiB(n)
                return (
                  <button key={n} aria-pressed={context === n} onClick={() => setInput(String(n))}>
                    <span>{tokensLabel(n)}</span>
                    <span className="mem-bar">
                      {parts.map((p) => <span key={p.kind} style={{
                        width: (p.kind === 'kv' ? size : p.mib) / max * 100 + '%', background: types[p.kind][1],
                      }} />)}
                    </span>
                    <span>{amount(size)}</span>
                    <b>{amount(weights + state + size)}</b>
                  </button>
                )
              })}
            </div>
            <p className="mem-foot">
              {info.kv_layers} 层注意力 · {info.head_count_kv} 个 KV 头 · K/V 维度 {info.head_dim}/{info.value_dim}
              {state > 0 && ' · 另有 ' + (info.n_layers! - info.kv_layers!) + ' 层使用固定大小的循环状态'}。
              KV 按 256 个 token 向上对齐{context !== padded && '，本次按 ' + padded.toLocaleString() + ' 个计算'}。
              {info.sliding_window ? '滑动窗口按完整上下文估算，实际用量可能更低。' : ''}
              {info.kv_layers !== info.n_layers && !state && '缺少循环状态参数，未计入该项。'}
            </p>
          </section>
        </div>
      )}
    </>
  )
}

function AllocationView({ records }: { records: Allocation[] }) {
  const [index, change] = useState(0)
  const [device, choose] = useState('')
  if (!records.length) return (
    <div className="banner">这次实验没有可用的缓冲区明细。可切换到「按模型估算」，或使用支持详细日志的 llama-bench 重新测试。</div>
  )
  const { buffers } = records[index]
  const location = (name: string) => /^(CPU|Host)|_Host$/i.test(name) ? '主机内存' : name
  const devices = [...new Set(buffers.map((p) => location(p.device)))]
  const onDevice = (name: string) => buffers.filter((p) => location(p.device) === name)
  const total = sum(buffers)
  return (
    <>
      <label className="mem-select">测试配置与上下文
        <select value={index} onChange={(e) => { change(Number(e.target.value)); choose('') }}>
          {records.map((r, i) => (
            <option key={i} value={i}>{r.label} · {r.context.toLocaleString()} token</option>
          ))}
        </select>
      </label>
      <div className="mem-grid">
        <Breakdown parts={device ? onDevice(device) : buffers} label={device || '缓冲区合计'}
          note="按 llama.cpp 日志中各缓冲区的分配量计算，包含内存映射和设备副本。进程常驻内存、整卡显存峰值可能与此不同。" />
        <section className="card pad mem-panel">
          <h2>按设备查看</h2>
          <p>点击设备可单独查看它的占用构成。各设备占比按本次记录的全部缓冲区计算。</p>
          <div className="mem-devices">
            {['', ...devices].map((d) => {
              const items = d ? onDevice(d) : buffers
              const mib = sum(items)
              return (
                <button key={d} aria-pressed={device === d} onClick={() => choose(d)}>
                  <span className="row space wrap">
                    <b>{!d ? '全部设备' : d === '主机内存' ? d : d + ' 显存'}</b>
                    <span>{amount(mib)} · {percent(100 * mib / total)}</span>
                  </span>
                  <span className="mem-bar">
                    {Object.keys(types).map((kind) => (
                      <span key={kind} style={{ width: 100 * sum(items.filter((p) => p.kind === kind)) / total + '%',
                        background: types[kind as Part['kind']][1] }} />
                    ))}
                  </span>
                  {d === '主机内存' && <small>{[...new Set(items.map((p) => p.device))].join(' · ')}</small>}
                </button>
              )
            })}
          </div>
          <p className="mem-foot">上下文小计包含日志中列出的 KV 缓存、循环状态、计算和输出缓冲区。同一配置只取首份可用记录。</p>
        </section>
      </div>
    </>
  )
}

export function MemoryAnalysis({ models, history, benchmarks, focus }: Props) {
  const runs = [...(benchmarks || []).filter((r) => r.code !== 'E006'), ...history]
    .filter((r) => r.status === 'completed').sort((a, b) => b.started.localeCompare(a.started))
  const [logged, setLogged] = useState(!!focus?.match(/^(GR|E001)-/))
  const [chosen, select] = useState(focus)
  const [runId, selectRun] = useState(focus)
  const run = runs.find((r) => r.id === runId) || runs[0]
  const model = models.find((m) => encodeURIComponent(m.path) === chosen)
    || models.find((m) => m.path === run?.model) || models[0]
  const url = logged ? run && 'profiler/memory/' + encodeURIComponent(run.id)
    : model && 'models/inspect?path=' + encodeURIComponent(model.path)
  const [response, setResponse] = useState<{ url: string; data?: GgufInfo | Allocation[]; error?: string }>()
  useEffect(() => {
    if (!url) return
    let active = true
    api<GgufInfo | Allocation[]>(url)
      .then((data) => { if (active) setResponse({ url, data }) })
      .catch((e) => { if (active) setResponse({ url, error: e.message }) })
    return () => { active = false }
  }, [url])
  const result = response?.url === url ? response : undefined
  const data = result?.data
  return (
    <div className="memory-analysis">
      <div className="row space wrap mem-heading">
        <h2 className="row"><MemoryStick size={19} />内存占用分析</h2>
        <div className="switch">
          <button aria-pressed={!logged} className={!logged ? 'on' : ''} onClick={() => setLogged(false)}>按模型估算</button>
          <button aria-pressed={logged} className={logged ? 'on' : ''} onClick={() => setLogged(true)}>实验分配记录</button>
        </div>
      </div>
      {!url ? <div className="card empty">
        {logged ? <>暂无可查看的实验。<a className="link" href="#benchmark">前往基准测试 →</a></>
          : <>模型库为空。<a className="link" href="#models">添加本地 GGUF 模型 →</a></>}
      </div> : (
        <div className="mem-body">
          {logged ? (
            <label className="mem-select">已完成的实验
              <select value={run.id} onChange={(e) => { selectRun(e.target.value); select(undefined) }}>
                {runs.map((r) => <option key={r.id} value={r.id}>
                  {date(r.started)} · {'code' in r ? r.code : 'E001'} · {modelName(r.model)}
                </option>)}
              </select>
            </label>
          ) : (
            <label className="mem-select">本地 GGUF 模型
              <select value={encodeURIComponent(model.path)} title={model.path} onChange={(e) => select(e.target.value)}>
                {models.map((m) => <option key={m.path} value={encodeURIComponent(m.path)}>{modelName(m.path)}</option>)}
              </select>
            </label>
          )}
          {result?.error ? <div className="error">{result.error}</div> : !data ? <div className="card pad">正在读取内存数据…</div>
            : Array.isArray(data) ? <AllocationView key={url} records={data} /> : <Estimate key={url} info={data} />}
        </div>
      )}
    </div>
  )
}
