import { useEffect, useState } from 'react'
import { ArrowUpRight, CircleAlert, Info } from 'lucide-react'
import { api, benchmarkNames, date, file, modelName, type Detail } from './api'
import type { GpuRun } from './gpuApi'
import {
  changes, changePercent, comparisonRun, fieldLabels, fields, initialPoints, metricLabels, overlaps,
  type ComparisonRun, type Field, type Metric, type Point, type Reading,
} from './comparisonData'
import { MetricHelp } from './MetricDocs'
import './experiment-comparison.css'

const colors = ['#554cce', '#088473', '#c16824', '#2872b5', '#a54880', '#6a8032']
const color = (i: number) => colors[i % colors.length]
const letter = (i: number) => i < 26 ? String.fromCharCode(65 + i) : String(i + 1)

function Badge({ index }: { index: number }) {
  return <span className="cmp-badge" style={{ background: color(index) }}>{letter(index)}</span>
}

type RecordRef = { code: string; id: string }
async function loadRun(record: RecordRef) {
  const id = encodeURIComponent(record.id)
  try {
    const detail = record.code === 'E001'
      ? await api<Detail>('experiments/' + id)
      : await api<GpuRun>('benchmarks/' + id)
    return comparisonRun(detail)
  } catch (e) {
    throw new Error(record.id + ' · ' + (e as Error).message)
  }
}

// The parent keys this view by its ordered list of IDs. Polls of /state
// should not reload the details or reset the user's baseline and levels.
export function ExperimentComparison({ records }: { records: RecordRef[] }) {
  const [runs, setRuns] = useState<ComparisonRun[]>()
  const [error, fail] = useState('')
  const [attempt, retry] = useState(0)
  useEffect(() => {
    let live = true
    Promise.all(records.map(loadRun))
      .then((data) => { if (live) setRuns(data) })
      .catch((e: Error) => { if (live) fail(e.message) })
    return () => { live = false }
  }, [attempt])
  if (error) return (
    <div className="error row space wrap" role="alert">
      {error}
      <button onClick={() => { fail(''); retry(attempt + 1) }}>重新读取</button>
    </div>
  )
  if (!runs) return <div className="card pad" role="status">正在读取 {records.length} 组实验…</div>
  return <Comparison runs={runs} />
}

function Comparison({ runs }: { runs: ComparisonRun[] }) {
  const [baseline, setBaseline] = useState(0)
  const [points, setPoints] = useState(() => initialPoints(runs))
  const base = points[baseline]
  const diffs = points.map((p) => changes(base, p))
  const metrics = (Object.keys(metricLabels) as Metric[]).filter((k) => points.some((p) => p.metrics[k]))
  const legacy = runs.flatMap((run, i) => run.legacy ? [letter(i)] : [])
  const scan = runs.some((r) => r.points.length > 1)
  const hasRanges = points.some((p) => metrics.some((m) => p.metrics[m]?.range))
  return (
    <div className="cmp-view">
      <div className="cmp-groups" role="radiogroup" aria-label="选择对照基线">
        {runs.map((run, i) => {
          const point = points[i]
          const c = point.config
          const active = i === baseline
          return (
            <section className={'card cmp-group' + (active ? ' is-base' : '')} key={run.id}>
              <div className="row space">
                <div className="row">
                  <Badge index={i} />
                  <strong title={run.model}>{modelName(run.model)}</strong>
                </div>
                <label>
                  <input type="radio" name="baseline" checked={active} aria-label={'以 ' + letter(i) + ' 组为基线'}
                    onChange={() => setBaseline(i)} />
                  {active ? '当前基线' : '设为基线'}
                </label>
              </div>
              <div className="cmp-setting">
                {c.kv && <b>KV {c.kv}</b>}
                {c.depth != null && <span>预填 {c.depth}</span>}
                {c.window != null && <span>每路窗口 {c.window}</span>}
                {!point.level && <span>Batch {c.batch}</span>}
                {run.points.length > 1 ? (
                  <select aria-label={letter(i) + ' 组测量档位'} value={run.points.indexOf(point)}
                    onChange={(e) => {
                      const next = run.points[Number(e.target.value)]
                      setPoints(points.map((p, j) => i === j ? next : p))
                    }}>
                    {run.points.map((p, j) => <option value={j} key={j}>{p.level}</option>)}
                  </select>
                ) : point.level && <span>{point.level}</span>}
              </div>
              <div className="row space wrap">
                <small title={benchmarkNames[run.code]}>{run.code} · {date(run.started)} · {c.repeats} {run.code === 'E006' ? '轮' : '次'}</small>
                <a className="link" href={'#report/' + encodeURIComponent(run.id)}
                  aria-label={'查看 ' + letter(i) + ' 组报告'} title={run.id}>报告 <ArrowUpRight size={14} /></a>
              </div>
              {run.skipped > 0 && <small>已排除 {run.skipped} 个失败或未验证的档位</small>}
            </section>
          )
        })}
      </div>
      {scan && <small>可切换每组的测量档位。同项目优先选用共同档位，没有交集时取各组首个有效档位。</small>}
      <Warnings baseline={baseline} diffs={diffs} />
      <div className="row space wrap">
        <h2 className="row">性能对照 <MetricHelp id="experiment_comparison" label="对照分析说明" /></h2>
        <small>变化相对 {letter(baseline)} 组{hasRanges && ' · 工形线为实测最小值至最大值'}</small>
      </div>
      <div className="cmp-charts">
        {metrics.map((metric) => (
          <MetricChart key={metric} metric={metric} baseline={baseline} points={points} />
        ))}
      </div>
      <small className="cmp-method">
        {runs.some((r) => ['E001', 'E002'].includes(r.code)) && 'E001、E002 的输入和生成速度取中位数。'}
        {metrics.includes('vram') && '显存取整卡使用峰值，包含其他进程。'}
        {metrics.includes('power') && '功耗按测量时长加权平均。'}
        {metrics.includes('throughput') && '并发总吞吐与单路生成速度分开统计。'}
        “—” 表示缺少测量值或无法计算相对变化。
      </small>
      <ConfigTable points={points} baseline={baseline} diffs={diffs} />
      {!!legacy.length && <small>{legacy.join('、')} 组为旧记录，未保存的负载参数按当时的默认设置补全。</small>}
    </div>
  )
}

function Warnings({ baseline, diffs }: { baseline: number; diffs: Field[][] }) {
  const warnings = diffs.flatMap((keys, i) => {
    if (keys.includes('code')) return [letter(i) + ' 组与基线的测试项目不同，测量方式可能不同']
    if (keys.length < 2) return []
    return [letter(i) + ' 组与基线在' + keys.map((k) => fieldLabels[k]).join('、') + '上有差异']
  })
  if (!warnings.length) return null
  return (
    <div className="cmp-warning" role="status">
      <CircleAlert size={17} />
      <div>
        <b>与 {letter(baseline)} 组相比，以下结果无法归因于单一变量。</b>
        {warnings.map((text) => <div key={text}>{text}。</div>)}
      </div>
    </div>
  )
}

function Delta({ base, current, higher }: { base?: Reading; current?: Reading; higher: boolean }) {
  const delta = changePercent(base, current)
  if (delta == null) return <span className="cmp-delta">—</span>
  const change = Number(delta.toFixed(2))
  const tone = !change ? '' : (change > 0) === higher ? ' better' : ' worse'
  return <span className={'cmp-delta' + tone}>{change > 0 ? '+' : ''}{change.toFixed(2)}%</span>
}

function MetricChart({ metric, baseline, points }: { metric: Metric; baseline: number; points: Point[] }) {
  const [label, unit, higher] = metricLabels[metric]
  const readings = points.map((p) => p.metrics[metric])
  const base = readings[baseline]
  const max = Math.max(...readings.map((r) => r?.range?.[1] ?? r?.value ?? 0)) || 1
  const position = (n: number) => (100 * n / max) + '%'
  const overlap = readings.flatMap((r, i) => i !== baseline && overlaps(base, r) ? [letter(i)] : [])
  return (
    <section className="card cmp-chart" aria-label={label}>
      <div className="row space">
        <h3>{label} <small>{unit}</small></h3>
        <small>{higher ? '越高越好' : '越低越好'}</small>
      </div>
      <div className="cmp-bars">
        {readings.map((r, i) => (
          <div className="cmp-reading" key={i}>
            <Badge index={i} />
            <div className="cmp-track" aria-hidden="true">
              {r && <div className="cmp-fill" style={{ width: position(r.value), background: color(i) }} />}
              {r?.range && <div className="cmp-whisker"
                style={{ left: position(r.range[0]), width: position(r.range[1] - r.range[0]) }} />}
            </div>
            <div className="cmp-measured">
              <b>{r?.value.toFixed(2) ?? '—'}</b>
              {r?.range && <small>{r.range[0].toFixed(2)} – {r.range[1].toFixed(2)}</small>}
            </div>
            {i === baseline ? <span className="cmp-delta">基线</span>
              : <Delta base={base} current={r} higher={higher} />}
          </div>
        ))}
      </div>
      {!!overlap.length && (metric === 'decode' || metric === 'prefill') && (
        <div className="row cmp-overlap"><Info size={14} />{overlap.join('、')} 组与基线的实测范围重叠，快慢可能随测量波动。</div>
      )}
    </section>
  )
}

function ConfigTable({ points, baseline, diffs }: { points: Point[]; baseline: number; diffs: Field[][] }) {
  const [all, showAll] = useState(false)
  const changed = new Set(diffs.flat())
  const visible = fields.filter((k) => changed.has(k) || ((all || !changed.size) && points.some((p) => p.config[k] != null)))
  return (
    <section className="card table-card cmp-config">
      <div className="row space wrap">
        <h2>配置对照 <small>{changed.size ? changed.size + ' 项不同' : '已记录的配置一致'}</small></h2>
        {!!changed.size && <label className="row">
          <input type="checkbox" checked={!all} onChange={(e) => showAll(!e.target.checked)} />只看差异
        </label>}
      </div>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>参数</th>
              {points.map((_, i) => <th key={i}><Badge index={i} /> {i === baseline && '基线'}</th>)}
            </tr>
          </thead>
          <tbody>
            {visible.map((k) => (
              <tr key={k}>
                <th scope="row">{fieldLabels[k]}</th>
                {points.map((p, i) => {
                  const value = p.config[k] ?? '—'
                  const text = k === 'code' ? value + ' · ' + benchmarkNames[value]
                    : k === 'model' ? file(String(value)) : value
                  return (
                    <td key={i} className={diffs[i].includes(k) ? 'cmp-changed' : ''} title={String(value)}>
                      {text}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
