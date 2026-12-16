import { useEffect, useState } from 'react'
import { Activity, ChevronRight, Download, FileChartColumn, RotateCcw, Search, TriangleAlert } from 'lucide-react'
import {
  api,
  best,
  date,
  file,
  labels,
  modelName,
  size,
  speed,
  states,
  type Experiment,
  type Detail,
} from './api'
import { Performance } from './Charts'
import { PublishButton } from './Leaderboard'

export function History({
  items,
  open,
  compact = false,
}: {
  items: Experiment[]
  open: (id: string) => void
  compact?: boolean
}) {
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('')
  const list = items.filter(
    (e) =>
      (!status || e.status === status) &&
      (file(e.model) + ' ' + e.id).toLowerCase().includes(query.toLowerCase()),
  )
  return (
    <div className="card table-card">
      {!compact && (
        <div className="row filters">
          <label className="search row">
            <Search size={16} />
            <input
              placeholder="搜索模型或实验编号"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </label>
          <select aria-label="筛选状态" value={status} onChange={(e) => setStatus(e.target.value)}>
            <option value="">全部状态</option>
            {['completed', 'failed', 'cancelled', 'running'].map((s) => (
              <option key={s} value={s}>
                {states[s]}
              </option>
            ))}
          </select>
        </div>
      )}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>模型</th>
              <th>测试时间</th>
              <th>线程数</th>
              <th>
                输入 <small>t/s</small>
              </th>
              <th>
                生成 <small>t/s</small>
              </th>
              <th>状态</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {list.map((e) => (
              <tr key={e.id} className="clickable" onClick={() => open(e.id)}>
                <td>
                  <button className="plain row" title={e.model}>
                    <FileChartColumn size={17} />
                    <span className="short">{modelName(e.model)}</span>
                  </button>
                </td>
                <td>{date(e.started)}</td>
                <td>{e.threads.join(' / ')}</td>
                <td>{speed(best(e, 'prefill'))}</td>
                <td>{speed(best(e, 'decode'))}</td>
                <td>
                  <span className={'tag ' + e.status}>{states[e.status]}</span>
                </td>
                <td>
                  <ChevronRight size={16} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!list.length && <div className="empty">没有符合条件的实验</div>}
    </div>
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
