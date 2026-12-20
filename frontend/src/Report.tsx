import { useEffect, useState } from 'react'
import { Activity, ChevronRight, Download, FileChartColumn, GitCompareArrows, RotateCcw, Search, TriangleAlert } from 'lucide-react'
import {
  api,
  benchmarkNames,
  best,
  date,
  file,
  labels,
  modelName,
  size,
  speed,
  states,
  type CenterRecord,
  type Experiment,
  type Detail,
} from './api'
import { Performance } from './Charts'
import { ExperimentComparison } from './ExperimentComparison'
import { PublishButton } from './Leaderboard'
import './benchmark-history.css'

function cpuEntry(e: Experiment) {
  return {
    id: e.id,
    code: 'E001',
    status: e.status,
    started: e.started,
    model: e.model,
    device: 'CPU',
    threads: e.threads.join(' / '),
    prefill: best(e, 'prefill')?.median_tokens_per_s,
    decode: best(e, 'decode')?.median_tokens_per_s,
    partial: false,
    error: e.error,
  }
}

const rate = (value?: number | null) => value?.toFixed(2) ?? '—'
const recordStates: Record<string, string> = { ...states, partial: '部分完成' }

export function History({
  items,
  extra = [],
  open,
  compact = false,
  comparison,
}: {
  items: Experiment[]
  extra?: CenterRecord[]
  open: (id: string) => void
  compact?: boolean
  comparison?: string
}) {
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('')
  const [code, setCode] = useState('')
  const [selection, select] = useState<string[]>([])
  useEffect(() => {
    if (comparison !== undefined) select(comparison.split(','))
  }, [comparison])
  const needle = query.trim().toLowerCase()
  const records = [...items.map(cpuEntry), ...extra]
    .map((e) => ({
      ...e,
      status: e.status === 'completed' && e.partial ? 'partial' : e.status,
      title: benchmarkNames[e.code] || e.code,
      time: Date.parse(e.started),
    }))
    .sort((a, b) => b.time - a.time)
  const eligible = new Map(records
    .filter((r) => (r.status === 'completed' || r.status === 'partial') && r.decode != null)
    .map((r) => [encodeURIComponent(r.id), r]))
  if (comparison !== undefined) {
    const keys = [...new Set(comparison.split(','))]
    const selected = keys.map((k) => eligible.get(k)).filter((r) => r !== undefined)
    if (selected.length < 2 || selected.length !== keys.length) {
      return <div className="error" role="alert">请点击“调整选择”，勾选至少两组已有有效成绩的实验。</div>
    }
    return <ExperimentComparison key={comparison} records={selected} />
  }
  const picked = [...new Set(selection.filter((k) => eligible.has(k)))]
  function toggle(key: string) {
    select(picked.includes(key) ? picked.filter((k) => k !== key) : [...picked, key])
  }
  const list = compact ? records.slice(0, 4) : records.filter((e) =>
    (!status || e.status === status) &&
    (!code || e.code === code) &&
    [file(e.model), e.id, e.code, e.title, e.device].join(' ').toLowerCase().includes(needle)
  )
  const concurrent = list.some((e) => e.code === 'E006')
  const sequential = !concurrent || list.some((e) => e.code !== 'E006')
  const hidden = picked.length - list.filter((e) => picked.includes(encodeURIComponent(e.id))).length
  return (
    <>
      {!compact && (
        <div className={'card history-selection row space wrap' + (picked.length ? ' active' : '')}>
          <div className="row" role="status">
            <GitCompareArrows size={18} />
            <b>{picked.length ? '已选 ' + picked.length + ' 组' : '多实验对照'}</b>
            <span>{hidden > 0 ? '含 ' + hidden + ' 组筛选外的实验' : picked.length < 2
              ? '勾选至少两组，比较配置和性能' : '默认以最先勾选的实验为基线，可在对照页切换'}</span>
          </div>
          <div className="row">
            {picked.length > 0 && <button className="link" onClick={() => select([])}>清空选择</button>}
            <button className="primary" disabled={picked.length < 2}
              onClick={() => { location.hash = 'history/compare/' + picked.join(',') }}>
              对照分析
            </button>
          </div>
        </div>
      )}
      <div className="card table-card benchmark-history">
        {!compact && (
          <div className="row filters wrap">
            <label className="search row">
              <Search size={16} />
              <input
                aria-label="搜索实验"
                placeholder="搜索模型、设备或实验编号"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <select aria-label="筛选测试项目" value={code} onChange={(e) => setCode(e.target.value)}>
              <option value="">全部测试项目</option>
              {Object.entries(benchmarkNames).map(([id, title]) => (
                <option key={id} value={id}>{id + ' · ' + title}</option>
              ))}
            </select>
            <select aria-label="筛选状态" value={status} onChange={(e) => setStatus(e.target.value)}>
              <option value="">全部状态</option>
              {['completed', 'partial', 'failed', 'cancelled', 'running'].map((s) => (
                <option key={s} value={s}>
                  {recordStates[s]}
                </option>
              ))}
            </select>
          </div>
        )}
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {!compact && <th className="record-check">对照</th>}
                <th>模型与设备</th>
                <th>测试项目</th>
                <th>测试时间</th>
                {sequential && <><th>输入 <small>t/s</small></th><th>生成 <small>t/s</small></th></>}
                {concurrent && <th>总吞吐 <small>t/s</small></th>}
                <th>状态</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {list.map((e) => {
                const key = encodeURIComponent(e.id)
                const checked = picked.includes(key)
                return (
                  <tr key={e.id} title={e.id} className={'clickable' + (checked ? ' picked' : '')} onClick={() => open(e.id)}>
                    {!compact && (
                      <td className="record-check" onClick={(event) => event.stopPropagation()}>
                        <label title={eligible.has(key) ? '加入或移出对照' : '没有可对照的有效成绩'}>
                          <input type="checkbox" checked={checked} disabled={!eligible.has(key)}
                            aria-label={'对照 ' + modelName(e.model) + ' · ' + date(e.started) + ' · ' + e.id}
                            onChange={() => toggle(key)} />
                        </label>
                      </td>
                    )}
                    <td className="record-model">
                      <button className="plain row" title={e.model} aria-label={'打开 ' + e.title + ' · ' + modelName(e.model)}>
                        <FileChartColumn size={17} />
                        <span className="short">{modelName(e.model)}</span>
                      </button>
                      <small className="record-device" title={e.device + ' · ' + e.threads + ' 线程'}>
                        {e.device.replace(/^NVIDIA (GeForce )?/, '')} · {e.threads} 线程
                      </small>
                    </td>
                    <td className="record-project">
                      <b>{e.code}</b>
                      <small className="record-subtitle">{e.title}</small>
                    </td>
                    <td className="record-time">{date(e.started)}</td>
                    {sequential && <>
                      <td className="record-rate" data-metric={e.code === 'E006' ? undefined : '输入'}>
                        {e.code === 'E006' ? '—' : rate(e.prefill)}
                      </td>
                      <td className="record-rate" data-metric={e.code === 'E006' ? undefined : '生成'}>
                        {e.code === 'E006' ? '—' : rate(e.decode)}
                      </td>
                    </>}
                    {concurrent && <td className="record-rate" data-metric={e.code === 'E006' ? '总吞吐' : undefined}>
                      {e.code === 'E006' ? rate(e.decode) : '—'}
                    </td>}
                    <td className="record-status">
                      <span className={'tag ' + e.status} title={e.error ?? undefined}>
                        {recordStates[e.status] ?? e.status}
                      </span>
                    </td>
                    <td>
                      <ChevronRight size={16} />
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {!list.length && <div className="empty">没有符合条件的实验</div>}
      </div>
    </>
  )
}

export function Report({
  id,
  rerun,
  analyze,
}: {
  id: string
  rerun: (e: Experiment) => void
  analyze?: () => void
}) {
  const [e, set] = useState<Detail>()
  const [tab, setTab] = useState('汇总')
  const [error, setError] = useState('')
  const url = 'experiments/' + encodeURIComponent(id)
  useEffect(() => {
    let live = true
    let timer: number
    async function update() {
      try {
        const exp = await api<Detail>(url)
        if (live) {
          set(exp)
          if (exp.status === 'running') timer = window.setTimeout(update, 2000)
        }
      } catch (err) {
        if (live) setError((err as Error).message)
      }
    }
    update()
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [id])
  if (error) return <div className="error">{error}</div>
  if (!e) return <div className="empty">正在读取实验记录…</div>
  return (
    <>
      <div className="heading row space">
        <div>
          <h1>
            实验报告 <span className={'tag ' + e.status}>{states[e.status]}</span>
          </h1>
          <p>
            {e.id} · {date(e.started)}
          </p>
        </div>
        <div className="row wrap">
          {analyze && e.summary.length > 0 && (
            <button onClick={analyze}>
              <Activity size={16} />
              性能分析 / Roofline
            </button>
          )}
          {e.status === 'completed' && <a className="btn" href={'#profiler/memory/' + e.id}>内存占用</a>}
          {e.status === 'completed' && e.summary.length > 0 && <PublishButton sourceId={e.id} />}
          {e.status !== 'running' && (
            <a className="btn" download href={'/api/' + url + '/report'}>
              <Download size={17} />
              导出 HTML
            </a>
          )}
          <button className="primary" onClick={() => rerun(e)}>
            <RotateCcw size={16} />
            按此配置复跑
          </button>
        </div>
      </div>
      <div className="card config-line">
        <b>{modelName(e.model)}</b>
        <span>{size(e.model_bytes)}</span>
        <span>CPU · {e.threads.join(' / ')} 线程</span>
        <span>每组 {e.repeats} 次</span>
        {e.workload && (
          <span>
            输入 {e.workload.prompt} / 生成 {e.workload.generation}
            {e.workload.depth ? ' · 预填 ' + e.workload.depth : ''}
            {' · Batch ' + e.workload.batch}
            {e.workload.ubatch ? ' / 微批 ' + e.workload.ubatch : ''}
          </span>
        )}
        {e.backend.build_number && <span>llama.cpp b{e.backend.build_number}</span>}
      </div>
      {e.error && (
        <div className="error">
          <TriangleAlert size={18} /> {e.error}
        </div>
      )}
      {e.summary.length > 0 && <Performance exp={e} />}
      <div className="card table-card">
        <div className="row space filters wrap">
          <div className="switch">
            {['汇总', '逐次样本', '运行记录'].map((t) => (
              <button key={t} className={tab === t ? 'on' : ''} onClick={() => setTab(t)}>
                {t}
              </button>
            ))}
          </div>
          <div className="row wrap">
            {(e.status === 'running'
              ? ['experiment.json']
              : ['summary.csv', 'samples.csv', 'experiment.json']
            ).map((name) => (
              <a key={name} className="link row" download href={'/api/' + url + '/files/' + name}>
                <Download size={14} />
                {name}
              </a>
            ))}
          </div>
        </div>
        <div className="scroll">
          {tab === '汇总' && (
            <table>
              <thead>
                <tr>
                  {['线程数', '阶段', '样本数', '中位数 (t/s)', '最小值', '最大值', '相对单线程'].map(
                    (k) => (
                      <th key={k}>{k}</th>
                    ),
                  )}
                </tr>
              </thead>
              <tbody>
                {e.summary.map((r) => (
                  <tr key={r.phase + r.threads}>
                    <td>{r.threads}</td>
                    <td>{labels[r.phase]}</td>
                    <td>
                      {r.count} / {e.repeats}
                    </td>
                    <td>
                      <b>{speed(r)}</b>
                    </td>
                    <td>{r.min_tokens_per_s.toFixed(2)}</td>
                    <td>{r.max_tokens_per_s.toFixed(2)}</td>
                    <td>{r.speedup_vs_1 ? r.speedup_vs_1.toFixed(2) + '×' : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {tab === '逐次样本' && (
            <table>
              <thead>
                <tr>
                  {['运行编号', '线程数', '阶段', '吞吐量 (t/s)', '进程峰值 (MiB)'].map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {e.samples.map((s) => (
                  <tr key={s.run + s.phase}>
                    <td>{s.run}</td>
                    <td>{s.threads}</td>
                    <td>{labels[s.phase]}</td>
                    <td>{s.tokens_per_s}</td>
                    <td>{s.process_peak_mib?.toFixed(2) ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {tab === '运行记录' && (
            <div className="runs">
              <p>
                {e.environment.cpu} · {e.environment.os} · {e.environment.power_plan}
              </p>
              {e.runs.map((run) => (
                <details key={run.id}>
                  <summary>
                    {run.id} · {states[run.status]} · 退出码 {run.exit_code ?? '—'}
                  </summary>
                  <code>{JSON.stringify(run.argv)}</code>
                  {run.error && <p>{run.error}</p>}
                  {['stdout', 'stderr'].map((stream) => (
                    <a
                      key={stream}
                      className="link"
                      href={'/api/' + url + '/raw/' + run.id + '.' + stream}
                      download
                    >
                      下载 {stream}　
                    </a>
                  ))}
                </details>
              ))}
            </div>
          )}
        </div>
        {!e.summary.length && tab !== '运行记录' && (
          <div className="empty">暂无有效样本，请查看运行记录。</div>
        )}
      </div>
    </>
  )
}
