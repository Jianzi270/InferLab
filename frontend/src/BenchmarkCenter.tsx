import { useEffect, useState, type ComponentProps } from 'react'
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  CircuitBoard,
  Cpu,
  Download,
  Layers,
  ListFilter,
  MessagesSquare,
  Network,
  RotateCcw,
  Rows3,
  Users,
} from 'lucide-react'
import { api, benchmarkNames, date, modelName, states } from './api'
import { Bench } from './Bench'
import { BenchmarkForm, tests } from './BenchmarkForm'
import { Results } from './AnalysisWorkspace'
import { BatchChart, LoadCharts } from './GpuCharts'
import { MetricHelp } from './MetricDocs'
import { gpuWorkloadText, type GpuDevice, type GpuRun, type GpuRow } from './gpuApi'
import './benchmark-center.css'

const projects = [
  ['E001', Cpu, 'CPU', '线程数', '输入、生成速度与加速比'],
  ['E002', CircuitBoard, 'GPU', '单卡负载 · 重复次数', '吞吐中位数、波动与功耗'],
  ['E003', Layers, '混合推理', 'GPU 层数', '实际卸载层数与显存峰值'],
  ['E004', Rows3, 'GPU', 'Batch 大小', '输入与生成速度'],
  ['E005', MessagesSquare, 'CPU / GPU', '预填长度', '后续生成速度与内存占用'],
  ['E006', Users, '服务部署', '并发请求数', '总吞吐、首 Token 与尾延迟'],
  ['E007', Network, 'GPU', '参与显卡', '多卡加速比与扩展效率'],
] as const
const filterOptions = ['全部测试', 'CPU', 'GPU', '混合推理', '服务部署']
type CenterProps = ComponentProps<typeof Bench> & { code?: string; replay?: string }
function useRecord(id?: string) {
  const [record, set] = useState<GpuRun>()
  const [error, fail] = useState('')
  useEffect(() => {
    if (!id) return
    let live = true
    api<GpuRun>('benchmarks/' + encodeURIComponent(id))
      .then((r) => {
        if (live) set(r)
      })
      .catch((e) => {
        if (live) fail(e.message)
      })
    return () => {
      live = false
    }
  }, [id])
  return { record, error }
}
export function BenchmarkCenter({ code, replay, ...props }: CenterProps) {
  const { data, max, preset, submitted, added } = props
  const [category, filter] = useState(filterOptions[0])
  const [devices, set] = useState<GpuDevice[]>()
  const [message, notify] = useState('')
  const [refresh, retry] = useState(0)
  const { record, error } = useRecord(replay)
  const project = projects.find(([id]) => id === code)
  useEffect(() => {
    if (!project || code === 'E001') return
    let live = true
    api<{ devices: GpuDevice[]; error: string | null }>('gpu?live=true')
      .then((s) => {
        if (live) {
          set(s.devices)
          notify(s.error || '')
        }
      })
      .catch((e) => {
        if (live) {
          set([])
          notify(e.message)
        }
      })
    return () => {
      live = false
    }
  }, [code, refresh, project])
  if (!project)
    return (
      <>
        <div className="suite-tabs row wrap" aria-label="筛选基准测试">
          <ListFilter size={17} />
          {filterOptions.map((k) => (
            <button key={k} aria-pressed={category === k} onClick={() => filter(k)}>
              {k}
            </button>
          ))}
        </div>
        <div className="suite-grid">
          {projects
            .filter(([, , type]) => category === filterOptions[0] || type.split(' / ').includes(category))
            .map(([id, Icon, type, variable, metric]) => {
              const latest =
                id === 'E001'
                  ? data.history.find((r) => r.status === 'completed')
                  : data.benchmarks?.find((r) => r.code === id && r.status === 'completed')
              return (
                <section key={id} className="card suite-tile" data-test={id}>
                  <div className="row space">
                    <div className="row">
                      <span className="suite-icon">
                        <Icon size={21} />
                      </span>
                      <b>{id}</b>
                    </div>
                    <span className="suite-kind">{type}</span>
                  </div>
                  <h2>
                    <a href={'#benchmark/' + id}>{benchmarkNames[id]}</a>
                  </h2>
                  <div className="suite-metrics">
                    <span>设置</span>
                    <strong>{variable}</strong>
                    <span>查看</span>
                    <strong>{metric}</strong>
                  </div>
                  <div className="suite-actions row space">
                    {latest ? (
                      <a
                        className="link"
                        href={'#report/' + latest.id}
                        title={modelName(latest.model) + ' · ' + date(latest.started)}
                      >
                        上次结果 · {date(latest.started).slice(5, 10)}
                      </a>
                    ) : (
                      <small>尚无测试记录</small>
                    )}
                    <a
                      href={'#benchmark/' + id}
                      aria-label={'配置 ' + id + ' ' + benchmarkNames[id]}
                      className="row"
                    >
                      配置测试 <ArrowRight size={15} />
                    </a>
                  </div>
                </section>
              )
            })}
        </div>
      </>
    )
  const [id, Icon, type] = project
  return (
    <>
      <div className="suite-head row space wrap">
        <div className="row">
          <span className="suite-icon">
            <Icon size={21} />
          </span>
          <h2 className="row">
            {id} · {benchmarkNames[id]}
            <span className="suite-kind">{type}</span>
          </h2>
        </div>
        <a className="link row" href="#benchmark">
          <ArrowLeft size={15} />
          全部测试
        </a>
      </div>
      {id === 'E001' ? (
        <Bench {...props} />
      ) : error ? (
        <div className="error">{error}</div>
      ) : !devices || (replay && !record) ? (
        <div className="card pad">读取测试配置…</div>
      ) : record && record.code !== id ? (
        <div className="error">历史记录与项目编号不符。</div>
      ) : (
        <>
          {message && (
            <div className="banner row space wrap">
              <span>
                {message} {id === 'E005' ? '仍可使用 CPU。' : ''}
              </span>
              <button onClick={() => retry((x) => x + 1)}>重新检测</button>
            </div>
          )}
          <BenchmarkForm
            code={id}
            data={data}
            max={max}
            previous={record}
            initialModel={preset.model}
            devices={devices}
            added={added}
            submitted={submitted}
          />
        </>
      )}
    </>
  )
}

const fmt = (n?: number | null) => (n == null ? '—' : n.toFixed(2))
function Standard({ run }: { run: GpuRun }) {
  const summary = run.rows[0]
  return (
    <>
      {summary && (
        <div className="kpi-strip">
          <div className="kpi-card">
            <small>输入中位数 · t/s</small>
            <strong>{fmt(summary.prefill)}</strong>
            <small>
              {fmt(summary.prefill_min)} – {fmt(summary.prefill_max)}
            </small>
          </div>
          <div className="kpi-card accent">
            <small>生成中位数 · t/s</small>
            <strong>{fmt(summary.decode)}</strong>
            <small>
              {fmt(summary.decode_min)} – {fmt(summary.decode_max)}
            </small>
          </div>
          <div className="kpi-card">
            <small>整卡显存峰值 · MiB</small>
            <strong>{fmt(summary.peak_mib)}</strong>
            <small>平均利用率 {fmt(summary.per_gpu[0]?.util_pct)}%</small>
          </div>
          <div className="kpi-card">
            <small>平均功耗 · W</small>
            <strong>{fmt(summary.avg_power_w)}</strong>
            <small>{fmt(summary.tokens_per_j)} Token/J</small>
          </div>
        </div>
      )}
      <div className="experiment-table">
        <table>
          <thead>
            <tr>
              <th>测量</th>
              <th>输入 t/s</th>
              <th>生成 t/s</th>
              <th>实际卸载</th>
              <th>显存峰值 MiB</th>
              <th>平均功耗 W</th>
            </tr>
          </thead>
          <tbody>
            {run.samples?.map((r) => (
              <tr key={r.sample}>
                <td>第 {r.sample} 次</td>
                {r.error ? (
                  <td className="experiment-error" colSpan={5}>
                    {r.error}
                  </td>
                ) : (
                  <>
                    <td>{fmt(r.prefill)}</td>
                    <td>{fmt(r.decode)}</td>
                    <td>
                      {r.offloaded} / {r.total_layers}
                    </td>
                    <td>{fmt(r.peak_mib)}</td>
                    <td>{fmt(r.avg_power_w)}</td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}
function Context({ rows }: { rows: GpuRow[] }) {
  const verified = rows
    .filter((r) => r.verified && r.decode)
    .sort((a, b) => a.context_tokens! - b.context_tokens!)
  const base = verified[0]
  const peak = Math.max(...verified.map((r) => r.decode!))
  return (
    <>
      <div className="experiment-table">
        <table>
          <thead>
            <tr>
              <th>预填 Token</th>
              <th>验证</th>
              <th>生成 t/s</th>
              <th>速度变化</th>
              <th>进程内存 MiB</th>
              <th>显存峰值 MiB</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.context_tokens}>
                <td>{r.context_tokens}</td>
                <td>{r.verified ? '已验证' : '未验证'}</td>
                {!r.verified ? (
                  <td className="experiment-error" colSpan={4}>
                    {r.error}
                  </td>
                ) : (
                  <>
                    <td>
                      <div className="speed-bar">
                        <b>{fmt(r.decode)}</b>
                        <i style={{ width: (r.decode! / peak) * 100 + '%' }} />
                      </div>
                    </td>
                    <td>{r === base ? '基准' : fmt((r.decode! / base.decode! - 1) * 100) + '%'}</td>
                    <td>{fmt(r.process_peak_mib)}</td>
                    <td>{fmt(r.peak_mib)}</td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

export function BenchmarkRecord({ id }: { id: string }) {
  const { record: run, error } = useRecord(id)
  if (error) return <div className="error">{error}</div>
  if (!run) return <div className="card pad">读取实验记录…</div>
  const code = run.code === '多卡' ? 'E007' : run.code!
  const ok = run.status === 'completed'
  const partial = ok && run.rows.some((r) => r.error)
  const view = run.kind === 'hybrid' || run.kind === 'multi' ? run.kind : 'gpu'
  const analyze = ok && run.kind !== 'context'
  return (
    <div className="experiment-stack">
      <div className="row space wrap">
        <div>
          <h1>{code + ' · ' + (benchmarkNames[code] || code)}</h1>
          <p>
            {date(run.started)} · {modelName(run.model)}
          </p>
        </div>
        <div className="row wrap">
          {analyze && (
            <a className="btn" href={'#profiler/' + view + '/' + id}>
              <Activity size={16} />
              性能分析
            </a>
          )}
          {ok && run.kind !== 'load' && <a className="btn" href={'#profiler/memory/' + id}>内存占用</a>}
          <a className="btn" href={'/api/benchmarks/' + id} download={id + '.json'}>
            <Download size={16} />
            实验 JSON
          </a>
          {code in tests && (
            <a className="btn primary" href={'#benchmark/' + code + '/' + id}>
              <RotateCcw size={15} />
              按原配置复测
            </a>
          )}
        </div>
      </div>
      <section className="card pad suite-report">
        <div className="row space wrap">
          <h2 className="row">
            实验结果
            <MetricHelp id="e001_e007_protocol" label="测量口径说明" />
          </h2>
          <span className={'tag ' + (partial ? '' : run.status)}>
            {partial ? '部分完成' : states[run.status!]}
          </span>
        </div>
        <p>
          {run.device_name}{run.backend && run.backend !== run.device_name ? ' · ' + run.backend : ''} · {run.threads} 线程 · {gpuWorkloadText(run)} · {id}
        </p>
        {run.error && <div className="error">{run.error}</div>}
        {!ok && <p>这次实验没有完整结束，已保存的样本仅供排查。</p>}
        {run.kind === 'standard' ? (
          <Standard run={run} />
        ) : run.kind === 'context' ? (
          <Context rows={run.rows} />
        ) : (
          <>
            {ok && run.kind === 'single' && <BatchChart run={run} />}
            {ok && run.kind === 'load' && <LoadCharts run={run} />}
            {!!run.rows.length && <Results run={run} />}
          </>
        )}
      </section>
    </div>
  )
}
