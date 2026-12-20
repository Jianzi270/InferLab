import { useEffect, useState, type ComponentProps } from 'react'
import { CircuitBoard, Compass, Cpu, FileText, Layers, MemoryStick, Network, Square } from 'lucide-react'
import { api, date, modelName, type State } from './api'
import { Profiler } from './Profiler'
import { GpuProfiler } from './GpuProfiler'
import { AnalysisOverview } from './AnalysisOverview'
import { MemoryAnalysis } from './MemoryAnalysis'
import { BatchChart, HybridCharts, LoadCharts } from './GpuCharts'
import { MetricHelp } from './MetricDocs'
import { gpuWorkloadText, type GpuRow, type GpuRun, type GpuState, type HybridAnalysis, type LoadAnalysis, type MultiAnalysis } from './gpuApi'
import './analysis-workspace.css'

const tabs = [
  ['overview', '总览对比', Compass],
  ['memory', '内存占用', MemoryStick],
  ['cpu', 'CPU 分析', Cpu],
  ['gpu', 'GPU 分析', CircuitBoard],
  ['hybrid', '混合推理', Layers],
  ['multi', '多卡分析', Network],
] as const
const gpuTab = (kind: string) => (kind === 'multi' || kind === 'hybrid' ? kind : 'gpu')
type Props = ComponentProps<typeof Profiler> & Pick<State, 'models' | 'benchmarks'> & {
  focus?: string
  sync: () => void
  cpuBusy: boolean
}
type Live = Omit<GpuState, 'profiles' | 'runs'>

export function AnalysisWorkspace({ sync, cpuBusy, focus, models, benchmarks, ...cpu }: Props) {
  const [data, setData] = useState<GpuState>()
  const [error, fail] = useState('')
  const [device, selectDevice] = useState('')
  const [tick, reload] = useState(0)
  const refresh = () => {
    reload((n) => n + 1)
    sync()
  }
  const id = cpu.initialExpId
  const job = data?.status
  const running = job?.status === 'running'
  const focused = data?.runs.find((r) => r.id === focus)
  const latest = focused || data?.runs[0]
  const auto = running ? gpuTab(job.kind) : 'overview'
  const tab = !id ? auto : (tabs.find(([key]) => key === id)?.[0] ?? 'cpu')
  const poll = tab === 'gpu' || tab === 'hybrid' || tab === 'multi' || running

  useEffect(() => {
    let stale = false
    let timer = 0
    let oldJob = ''
    async function read(full: boolean) {
      try {
        let result = await api<Live>('gpu' + (full ? '' : '?live=true'))
        if (stale) return
        const key = result.status.id + ':' + result.status.status
        if (!full && key !== oldJob) {
          result = await api<GpuState>('gpu')
          if (stale) return
          sync()
        }
        oldJob = key
        setData((prev) => ({ ...prev, ...result }) as GpuState)
        fail('')
        if (poll || result.status.status === 'running') timer = window.setTimeout(() => read(false), 1000)
      } catch (e) {
        if (stale) return
        fail((e as Error).message)
        timer = window.setTimeout(() => read(true), 4000)
      }
    }
    read(true)
    return () => {
      stale = true
      window.clearTimeout(timer)
    }
  }, [tick, poll])

  const uuid =
    device ||
    (latest && gpuTab(latest.kind) === tab && (focused || data?.devices.some((d) => d.uuid === latest.uuid))
      ? latest.uuid
      : data?.devices[0]?.uuid || data?.profiles[0]?.device.uuid || latest?.uuid || '')
  const blocked = cpu.benchBusy || cpuBusy

  return (
    <>
      <div className="analysis-tabs" aria-label="性能分析类型">
        {tabs.map(([key, label, Icon]) => (
          <a href={'#profiler/' + key} key={key} aria-current={tab === key ? 'page' : undefined}>
            <Icon size={16} />
            {label}
          </a>
        ))}
      </div>
      {error && <div className="error">{error}</div>}
      {running && (
        <div className="banner row space" role="status">
          <span>{job.progress}</span>
          <button
            onClick={() =>
              api('gpu/cancel', {})
                .then(refresh)
                .catch((e) => fail(e.message))
            }
          >
            <Square size={13} />
            取消 GPU 任务
          </button>
        </div>
      )}
      {job?.status === 'failed' && gpuTab(job.kind) === tab && <div className="error">{job.error}</div>}
      {job?.status === 'cancelled' && gpuTab(job.kind) === tab && <div className="banner">任务已取消</div>}

      {tab === 'overview' ? (
        <AnalysisOverview hardware={cpu.hardware} experiments={cpu.experiments} gpu={data} />
      ) : tab === 'memory' ? (
        <MemoryAnalysis models={models} history={cpu.experiments} benchmarks={benchmarks} focus={focus} />
      ) : tab === 'cpu' ? (
        <Profiler
          {...cpu}
          initialExpId={id === 'cpu' ? undefined : id}
          benchBusy={cpu.benchBusy || running}
        />
      ) : !data ? (
        <div className="card pad">读取 GPU 信息…</div>
      ) : tab === 'gpu' ? (
        <GpuProfiler
          focus={focused}
          state={data}
          uuid={uuid}
          onDevice={selectDevice}
          refresh={refresh}
          benchBusy={blocked}
          renderScaling={(run) => (
            <GpuScalingSection
              focus={focused}
              key={'scale-' + uuid}
              state={data}
              uuid={uuid}
              singleRun={run}
            />
          )}
        />
      ) : (
        <HybridMultiWorkspace
          focus={focus}
          key={tab + uuid}
          kind={tab}
          state={data}
          uuid={uuid}
        />
      )}
    </>
  )
}

function useNonSingleAnalysis(run?: GpuRun, profileId?: string) {
  const [data, setData] = useState<HybridAnalysis | LoadAnalysis | MultiAnalysis>()
  const runId = run && run.kind !== 'single' ? run.id : ''
  useEffect(() => {
    if (!runId) {
      setData(undefined)
      return
    }
    let active = true
    const qs = profileId ? '?profile_id=' + encodeURIComponent(profileId) : ''
    api<HybridAnalysis | LoadAnalysis | MultiAnalysis>('gpu/analyze/' + encodeURIComponent(runId) + qs)
      .then((res) => {
        if (active) setData(res)
      })
      .catch(() => {
        if (active) setData(undefined)
      })
    return () => {
      active = false
    }
  }, [runId, profileId])
  return data
}

function GpuScalingSection({
  state,
  uuid,
  singleRun,
  focus,
}: {
  focus?: GpuRun
  state: GpuState
  uuid: string
  singleRun?: GpuRun
}) {
  const [sub, setSub] = useState<'single' | 'load'>(focus?.kind === 'load' ? 'load' : 'single')
  const [loadId, setLoadId] = useState(focus?.id ?? '')
  const loadRuns = state.runs.filter((r) => r.uuid === uuid && r.kind === 'load')
  const loadRun = loadRuns.find((r) => r.id === loadId) ?? loadRuns[0]
  const current =
    sub === 'single'
      ? singleRun?.kind === 'standard'
        ? state.runs.find((r) => r.uuid === uuid && r.kind === 'single')
        : singleRun
      : loadRun
  const matchedProfile = state.profiles.find((p) => p.device.uuid === uuid)
  const loadAnalysis = useNonSingleAnalysis(sub === 'load' ? loadRun : undefined, matchedProfile?.id)
  const reportBase = current
    ? `/api/gpu/report/${encodeURIComponent(current.id)}${matchedProfile ? '?profile_id=' + encodeURIComponent(matchedProfile.id) + '&' : '?'}`
    : ''

  return (
    <section className="card pad">
      <div className="row space wrap">
        <div className="row wrap">
          <h2 className="row">
            {sub === 'single' ? 'Batch 扫描扩展曲线' : '多用户并发压测曲线'}
            <MetricHelp id={sub === 'single' ? 'batch_ubatch' : 'concurrency_scaling'} />
          </h2>
          <div className="switch">
            <button type="button" className={sub === 'single' ? 'on' : ''} onClick={() => setSub('single')}>
              Batch 扫描
            </button>
            <button type="button" className={sub === 'load' ? 'on' : ''} onClick={() => setSub('load')}>
              并发压测 ({loadRuns.length})
            </button>
          </div>
        </div>
        <div className="row wrap">
          {sub === 'load' && loadRuns.length > 1 && (
            <select
              aria-label="并发压测记录"
              value={loadRun?.id ?? ''}
              onChange={(e) => setLoadId(e.target.value)}
            >
              {loadRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  {date(r.started)} · {modelName(r.model)}
                </option>
              ))}
            </select>
          )}
          {sub === 'load' && loadRun && (
            <>
              <a className="btn" href={reportBase + 'format=html'} download>
                <FileText size={14} />
                HTML
              </a>
              <a className="btn" href={reportBase + 'format=md'} download>
                <FileText size={14} />
                MD
              </a>
            </>
          )}
        </div>
      </div>

      {current ? (
        <>
          <small>
            {modelName(current.model)} · {current.device_name} · {current.backend} · {current.threads} 线程 ·{' '}
            {gpuWorkloadText(current)} · {date(current.started)}
          </small>
          {sub === 'single' ? <BatchChart run={current} /> : <LoadCharts run={current} />}
          {loadAnalysis?.kind === 'load' && loadAnalysis.insights.length > 0 && (
            <div className="insights-list section-gap">
              {loadAnalysis.insights.map((ins, i) => (
                <div key={i} className={'insight-item sev-' + ins.severity}>
                  <b>{ins.title}</b>
                  <p>{ins.detail}</p>
                </div>
              ))}
            </div>
          )}
          <Results run={current} />
        </>
      ) : (
        <div className="empty">
          <p>尚无{sub === 'single' ? ' Batch 扫描' : '并发压测'}记录</p>
          <a className="btn" href={sub === 'single' ? '#benchmark/E004' : '#benchmark/E006'}>
            前往基准测试 →
          </a>
        </div>
      )}
    </section>
  )
}

function HybridMultiWorkspace({
  kind,
  state,
  uuid,
  focus,
}: {
  focus?: string
  kind: 'hybrid' | 'multi'
  state: GpuState
  uuid: string
}) {
  const records = state.runs.filter((r) => r.kind === kind)
  const [selected, select] = useState(focus ?? '')
  const current = records.find((r) => r.id === selected) ?? records[0]
  const matchedProfile = state.profiles.find((p) => p.device.uuid === (current?.uuid || uuid))
  const analysis = useNonSingleAnalysis(current, matchedProfile?.id)
  const reportBase = current
    ? `/api/gpu/report/${encodeURIComponent(current.id)}${matchedProfile ? '?profile_id=' + encodeURIComponent(matchedProfile.id) + '&' : '?'}`
    : ''
  const title = kind === 'hybrid' ? '卸载层数扫描' : '多卡扩展'

  return (
    <div className="experiment-stack">
      <section className="card pad">
        <div className="row space wrap">
          <div className="row wrap">
            <h2 className="row">
              {kind === 'hybrid' ? 'CPU + GPU 混合推理分析' : '多卡 GPU 扩展分析'}
              <MetricHelp id={kind === 'hybrid' ? 'hybrid_offload' : 'multi_gpu_scaling'} />
            </h2>
            {records.length > 0 && (
              <select
                aria-label="实验记录"
                value={current?.id ?? ''}
                onChange={(e) => select(e.target.value)}
              >
                {records.map((r) => (
                  <option key={r.id} value={r.id}>
                    {date(r.started)} · {modelName(r.model)} · {r.device_name}
                  </option>
                ))}
              </select>
            )}
          </div>
          {current && (
            <div className="row wrap">
              <a className="btn" href={reportBase + 'format=html'} download>
                <FileText size={14} />
                HTML 报告
              </a>
              <a className="btn" href={reportBase + 'format=md'} download>
                <FileText size={14} />
                Markdown
              </a>
            </div>
          )}
        </div>
      </section>

      {current ? (
        <section className="card pad">
          <div className="row space wrap">
            <h2>{title}结果与曲线</h2>
            <small>
              {modelName(current.model)} · {current.device_name} · {current.backend} · {current.threads} 线程 ·{' '}
              {gpuWorkloadText(current)} · {date(current.started)}
            </small>
          </div>
          {analysis?.kind === 'hybrid' && (
            <>
              <HybridSummary analysis={analysis} />
              <HybridCharts analysis={analysis} />
            </>
          )}
          {analysis?.kind === 'multi' && analysis.insights.length > 0 && (
            <div className="insights-list section-gap">
              {analysis.insights.map((ins, i) => (
                <div key={i} className={'insight-item sev-' + ins.severity}>
                  <b>{ins.title}</b>
                  <p>{ins.detail}</p>
                </div>
              ))}
            </div>
          )}
          <Results run={current} />
        </section>
      ) : (
        <section className="card empty">
          <p>尚无{kind === 'hybrid' ? '混合推理卸载' : '多卡扩展'}实验记录</p>
          <a className="btn" href={kind === 'hybrid' ? '#benchmark/E003' : '#benchmark/E007'}>
            前往基准测试 →
          </a>
        </section>
      )}
    </div>
  )
}

function HybridSummary({ analysis: a }: { analysis: HybridAnalysis }) {
  const opt = a.optimal
  return (
    <div className="hybrid-summary section-gap">
      <div className="cache-tiers gpu-metrics">
        <div className="cache-tier">
          <small>推荐卸载层数</small>
          <strong>
            {opt
              ? opt.total_layers
                ? `${opt.offloaded} / ${opt.total_layers} 层`
                : `${opt.layers} 层`
              : '—'}
          </strong>
          <small>{opt?.speedup_vs_cpu ? `较纯 CPU ${opt.speedup_vs_cpu.toFixed(2)}×` : '最快安全配置'}</small>
        </div>
        <div className="cache-tier">
          <small>推荐配置速度</small>
          <strong>{opt?.decode != null ? opt.decode.toFixed(2) + ' t/s' : '—'}</strong>
          <small>显存峰值 {opt?.peak_mib != null ? opt.peak_mib.toFixed(0) + ' MiB' : '—'}</small>
        </div>
        <div className="cache-tier">
          <small>最大安全卸载</small>
          <strong>{a.max_safe_layers != null ? a.max_safe_layers + ' 层' : '—'}</strong>
          <small>{a.failed_count > 0 ? `${a.failed_count} 组超限失败` : '测试档位均成功'}</small>
        </div>
        <div className="cache-tier">
          <small>显存 / PCIe 带宽比</small>
          <strong>{a.vram_to_pcie_ratio != null ? a.vram_to_pcie_ratio.toFixed(0) + '×' : '—'}</strong>
          <small>{a.pcie_bw_gbs ? `PCIe ${a.pcie_bw_gbs.toFixed(1)} GB/s` : '运行同卡微基准获取'}</small>
        </div>
      </div>

      {opt && opt.gpu_weight_pct != null && (
        <div className="split-bar-card">
          <div className="row space">
            <small>
              推荐档位权重分布：GPU {opt.gpu_buffer_mib.toFixed(0)} MiB ({opt.gpu_weight_pct.toFixed(1)}%)
            </small>
            <small>
              CPU {opt.cpu_buffer_mib.toFixed(0)} MiB ({(100 - opt.gpu_weight_pct).toFixed(1)}%)
            </small>
          </div>
          <div className="split-track">
            <div className="split-gpu" style={{ width: opt.gpu_weight_pct + '%' }} />
          </div>
        </div>
      )}

      {a.insights.length > 0 && (
        <div className="insights-list">
          {a.insights.map((ins, i) => (
            <div key={i} className={'insight-item sev-' + ins.severity}>
              <b>{ins.title}</b>
              <p>{ins.detail}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

const fmt = (x?: number | null) => (x == null ? '—' : x.toFixed(2))
export function Results({ run }: { run: GpuRun }) {
  const { rows, kind } = run
  const load = kind === 'load'
  const multi = kind === 'multi'
  const best = Math.max(...rows.map((r) => r.decode || 0))
  const base = rows.find((r) =>
    multi ? r.devices.length === 1 : kind === 'hybrid' ? r.layers === 0 : false,
  )?.decode
  const name = (r: GpuRow) =>
    multi
      ? r.devices.length + ' 卡'
      : load
        ? r.concurrency + ' 并发'
        : kind === 'hybrid'
          ? r.layers === 999
            ? '全部'
            : r.layers + ' 层'
          : 'Batch ' + r.batch
  return (
    <>
      <div className="experiment-table">
        <table>
          <thead>
            <tr>
              <th>档位</th>
              <th>{load ? '总吞吐' : '生成'} t/s</th>
              {load ? (
                <>
                  <th>人均 t/s</th>
                  <th>首 Token ms</th>
                  <th>间隔 ms</th>
                  <th>P95 ms</th>
                  <th>P99 ms</th>
                  <th>请求数</th>
                </>
              ) : (
                <>
                  <th>输入 t/s</th>
                  <th>实际卸载</th>
                  {(multi || kind === 'hybrid') && <th>加速比</th>}
                  {multi && <th>扩展效率</th>}
                </>
              )}
              <th>显存峰值 MiB</th>
              <th>整卡均功耗 W</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                <td>{name(r)}</td>
                {r.error ? (
                  <td colSpan={load ? 9 : multi ? 7 : kind === 'hybrid' ? 6 : 5} className="experiment-error">
                    {r.error}
                  </td>
                ) : (
                  <>
                    <td>
                      <div className="speed-bar">
                        <b>{fmt(r.decode)}</b>
                        <i style={{ width: ((r.decode || 0) / best) * 100 + '%' }} />
                      </div>
                    </td>
                    {load ? (
                      <>
                        <td>{fmt(r.decode! / r.concurrency!)}</td>
                        <td>{fmt(r.ttft_ms)}</td>
                        <td>{fmt(r.itl_ms)}</td>
                        <td>{fmt(r.p95_ms)}</td>
                        <td>{fmt(r.p99_ms)}</td>
                        <td>{r.request_count}</td>
                      </>
                    ) : (
                      <>
                        <td>{fmt(r.prefill)}</td>
                        <td>
                          {r.offloaded ?? '—'}
                          {r.total_layers && ' / ' + r.total_layers}
                        </td>
                        {(multi || kind === 'hybrid') && <td>{base ? fmt(r.decode! / base) + '×' : '—'}</td>}
                        {multi && (
                          <td>{base ? fmt((100 * r.decode!) / base / r.devices.length) + '%' : '—'}</td>
                        )}
                      </>
                    )}
                    <td>{fmt(r.peak_mib)}</td>
                    <td>{fmt(r.avg_power_w)}</td>
                  </>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {(multi || kind === 'hybrid') &&
        rows
          .filter((r) => !r.error)
          .map((r, i) => (
            <details key={i}>
              <summary>{name(r)} · 模型分配与设备采样</summary>
              <p>
                模型缓冲区（MiB）{' '}
                {Object.entries(r.buffers_mib ?? {})
                  .map(([k, v]) => k + ' ' + fmt(v))
                  .join(' · ') || '未提供'}
              </p>
              {r.per_gpu.map((s) => (
                <p key={s.uuid}>
                  {run.devices.find((d) => d.uuid === s.uuid)?.name} · {s.uuid.slice(-6)}
                  {' · 峰值 ' +
                    fmt(s.peak_mib) +
                    ' MiB · 平均利用率 ' +
                    fmt(s.util_pct) +
                    '% · ' +
                    fmt(s.avg_power_w) +
                    ' W'}
                </p>
              ))}
            </details>
          ))}
    </>
  )
}
