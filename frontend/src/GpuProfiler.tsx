import { useEffect, useState, type ReactNode } from 'react'
import {
  Activity,
  Download,
  FileText,
  Gauge,
  GitCompareArrows,
  Monitor,
  Play,
  ShieldAlert,
  Zap,
} from 'lucide-react'
import { api, date, modelName, size } from './api'
import { Architecture, fmt, Microbench, Roofline, Telemetry } from './GpuCharts'
import { PublishButton } from './Leaderboard'
import { MetricHelp } from './MetricDocs'
import { gpuWorkloadText, type GpuAnalysis, type GpuBottleneckDim, type GpuProfile, type GpuRow, type GpuRun, type GpuState } from './gpuApi'
import './gpu-profiler.css'

type GpuTopic = 'roofline' | 'microbench' | 'scaling' | 'arch' | 'all'

type Props = {
  focus?: GpuRun
  state: GpuState
  uuid: string
  onDevice: (uuid: string) => void
  refresh: () => void
  benchBusy: boolean
  renderScaling: (run: GpuRun | undefined) => ReactNode
}

function exportJson(name: string, data: unknown) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
  a.download = name + '.json'
  a.click()
  window.setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

function useAnalysis(runId?: string, profileId?: string) {
  const [result, setResult] = useState<{ path: string; analysis?: GpuAnalysis; error?: string }>()
  const [attempt, retry] = useState(0)
  const path = runId ? 'gpu/analyze/' + encodeURIComponent(runId)
    + (profileId ? '?profile_id=' + encodeURIComponent(profileId) : '') : ''
  useEffect(() => {
    if (!path) return
    let active = true
    api<GpuAnalysis>(path).then((a) => {
      if (!active) return
      if (a.run_id !== runId || a.profile_id !== (profileId ?? null)) {
        setResult({ path, error: '返回的实验或快照与当前选择不符。' })
      } else setResult({ path, analysis: a })
    }).catch((e: Error) => {
      if (active) setResult({ path, error: e.message })
    })
    return () => { active = false }
  }, [path, runId, profileId, attempt])
  return {
    ...(result?.path === path ? result : {}),
    retry: () => { setResult(undefined); retry((n) => n + 1) },
  }
}

const time = (s: string) => new Date(s).toLocaleString('sv-SE')
const labelRun = (run: GpuRun) => (run.kind==='standard'?'E002 · ':'E004 · ') + time(run.started) + ' · ' + run.backend + ' · ' + modelName(run.model)
const labelSnapshot = (p: GpuProfile) =>
  time(p.started) + (p.mode === 'quick' ? ' · 快速' : ' · 完整') + ' · ' + fmt(p.summary.measured_read_gbs, ' GB/s')
const best = (run: GpuRun) => run.rows.filter((r) => !r.error && r.decode != null)
  .sort((a, b) => b.decode! - a.decode!)[0] as GpuRow | undefined

const CONF_LABEL: Record<string, string> = { high: '高可信', medium: '中可信', low: '低可信' }
const STATUS_LABEL: Record<GpuBottleneckDim['status'], string> = {
  primary: '主瓶颈',
  secondary: '次要因素',
  clear: '正常',
  unmeasured: '未测量',
}

export function GpuProfiler({ state, uuid, onDevice, refresh, benchBusy, renderScaling, focus }: Props) {
  const [selection, select] = useState({ profile: '', run: focus?.id ?? '' })
  const [topic, setTopic] = useState<GpuTopic>(focus?.kind === 'load' ? 'scaling' : 'roofline')
  const [starting, setStarting] = useState(false)
  const [message, setMessage] = useState('')
  const single = state.runs.filter((r) => r.kind === 'single' || r.kind === 'standard')
  const devices = new Map(state.devices.map((d) => [d.uuid, d.index + ' · ' + d.name]))
  for (const { device } of state.profiles) {
    if (!devices.has(device.uuid)) devices.set(device.uuid, device.name + ' · 离线')
  }
  for (const r of state.runs) {
    if (!devices.has(r.uuid)) devices.set(r.uuid, r.device_name + ' · 离线')
  }
  const device = state.devices.find((d) => d.uuid === uuid)
  const sample = state.samples.find((s) => s.uuid === uuid)
  const profiles = state.profiles.filter((p) => p.device.uuid === uuid)
  const runs = single.filter((r) => r.uuid === uuid)
  useEffect(() => {
    if (!focus) select((prev) => prev.run ? { ...prev, run: '' } : prev)
  }, [runs[0]?.id,focus?.id])
  const p = profiles.find((p) => p.id === selection.profile) ?? profiles[0]
  const run = runs.find((r) => r.id === selection.run) ?? runs[0]
  const report = useAnalysis(run?.id, p?.id)
  const a = report.analysis
  const disabled = !device || starting || benchBusy || state.status.status === 'running'
  const reportBase = run
    ? `/api/gpu/report/${encodeURIComponent(run.id)}${p ? '?profile_id=' + encodeURIComponent(p.id) + '&' : '?'}`
    : ''

  async function start(mode: 'quick' | 'full') {
    setMessage('')
    setStarting(true)
    try {
      await api('gpu/probe', { uuid, mode })
      select((prev) => ({ ...prev, profile: '' }))
      refresh()
    } catch (e) {
      setMessage((e as Error).message)
    } finally {
      setStarting(false)
    }
  }

  if (!devices.size) return (
    <div className="gpu-panel">
      <section className="card pad">
        <h2 className="row"><Monitor size={18} className="accent-icon" />未检测到 NVIDIA 显卡</h2>
        <p>请在运行 InferLab 服务的机器上检查 NVIDIA 驱动和 nvidia-smi。显存与算力微基准需要 CUDA Toolkit 中的 NVRTC 和 cuBLAS。</p>
        {state.error && <p>{state.error}</p>}
        <button className="section-gap" onClick={refresh}>重新检测</button>
      </section>
    </div>
  )

  return (
    <div className="gpu-panel">
      {/* Compact Control Card + Collapsible Test Launcher + Live Heartbeat Strip */}
      <section className="card pad">
        <div className="gpu-fields">
          <label>分析目标实验
            <select value={run?.id ?? ''} title={run && labelRun(run)} disabled={!runs.length}
              onChange={(e) => select({ ...selection, run: e.target.value })}>
              {!runs.length && <option value="">尚无单卡实验</option>}
              {runs.map((r) => <option key={r.id} value={r.id}>{labelRun(r)}</option>)}
            </select>
          </label>
          <label>分析设备
            <select value={uuid} title={devices.get(uuid)} onChange={(e) => {
              onDevice(e.target.value)
              select({ profile: '', run: '' })
              setMessage('')
            }}>
              {[...devices].map(([id, label]) => <option key={id} value={id}>{label} · {id.slice(-6)}</option>)}
            </select>
          </label>
          <label>硬件快照
            <select value={p?.id ?? ''} title={p && labelSnapshot(p)} disabled={!profiles.length}
              onChange={(e) => select({ ...selection, profile: e.target.value })}>
              {!profiles.length && <option value="">尚未运行 CUDA 微基准</option>}
              {profiles.map((p) => <option key={p.id} value={p.id}>{labelSnapshot(p)}</option>)}
            </select>
          </label>
        </div>

        <div className="row space wrap section-gap">
          <div className="row wrap">
            <button disabled={disabled} onClick={() => start('quick')}><Zap size={15} />快速测算</button>
            <button disabled={disabled} className="primary" onClick={() => start('full')}>
              <Play size={15} fill="currentColor" />{p ? '重测' : '运行'}硬件微基准
            </button>
          </div>
          <div className="row wrap">
            {run && <PublishButton key={run.id} sourceId={run.id} />}
            {a && (
              <>
                <a className="btn" href={reportBase + 'format=html'} download><FileText size={15} />HTML 报告</a>
                <a className="btn" href={reportBase + 'format=md'} download><FileText size={15} />Markdown</a>
                <button onClick={() => exportJson(a.run_id + '-analysis', { analysis: a, run, profile: p })}>
                  <Download size={15} />分析 JSON
                </button>
              </>
            )}
            {p && <button onClick={() => exportJson(p.id, p)}><Download size={15} />快照 JSON</button>}
          </div>
        </div>

        {/* 1-Line Live GPU Heartbeat Strip */}
        {device && sample ? (
          <div className="gpu-heartbeat row space wrap">
            <div className="row wrap">
              <span className="hb-live"><Activity size={13} />实时状态</span>
              <span>利用率 <b>{fmt(sample.util_pct, '%', 0)}</b></span>
              <span>显存 <b>{sample.memory_used_mib != null ? (sample.memory_used_mib / 1024).toFixed(1) : '—'} / {sample.memory_total_mib != null ? (sample.memory_total_mib / 1024).toFixed(0) : '—'} GiB</b></span>
              <span>功耗 <b>{fmt(sample.power_w, ' W', 0)}</b></span>
              <span>温度 <b>{fmt(sample.temperature_c, ' °C', 0)}</b></span>
              <span>核心/显存 <b>{fmt(sample.core_mhz, '', 0)} / {fmt(sample.memory_mhz, ' MHz', 0)}</b></span>
              <span className={sample.throttled ? 'gpu-warn' : ''}>
                降频 <b>{sample.throttled ? '受限' : sample.throttled === false ? '正常' : '未知'}</b>
              </span>
            </div>
            <button type="button" className="link" onClick={() => setTopic('arch')}>
              实时曲线 →
            </button>
          </div>
        ) : !device ? (
          <p className="gpu-warn">当前设备离线，仅可查看历史快照与实验记录。</p>
        ) : null}

        {state.error && <p className="gpu-warn">{state.error}</p>}
        {message && <div role="alert" className="error">{message}</div>}
        {p?.warnings.map((w, i) => <p className="gpu-warn" key={i}>{w}</p>)}
      </section>

      {/* Always-Visible Layer 1: 4-KPI Summary Strip + Hero Diagnosis & Ceiling */}
      {report.error ? (
        <div className="error" role="alert">
          {report.error} <button className="link" onClick={report.retry}>重试分析</button>
        </div>
      ) : run && !a ? (
        <div role="status" className="banner">正在分析单卡推理实验…</div>
      ) : null}

      {a && run && (
        <>
          <section className="kpi-strip" aria-label="GPU 核心性能摘要">
            <div className="kpi-card">
              <small>文本生成 Decode <MetricHelp id="decode" /></small>
              <strong>{fmt(a.actual_tps, ' t/s', 2)}</strong>
              <small>Batch {a.best.batch} · 等效 {fmt(a.effective_bw_gbs, ' GB/s', 1)}</small>
            </div>
            <div className="kpi-card">
              <small>输入处理 Prefill <MetricHelp id="prefill" /></small>
              <strong>{fmt(a.best.prefill, ' t/s', 1)}</strong>
              <small>{run.backend} · {run.threads} 线程</small>
            </div>
            <div className="kpi-card">
              <small>估算上限达成率 <MetricHelp id="attainment" /></small>
              <strong>{fmt(a.attainment_pct, '%', 1)}</strong>
              <small>显存读带宽 {fmt(p?.summary.measured_read_gbs, ' GB/s', 1)}</small>
            </div>
            <div className="kpi-card accent">
              <small>主瓶颈结论 <MetricHelp id="gpu_bottlenecks" /></small>
              <strong>{a.bottleneck?.primary_label || '待测微基准'}</strong>
              <small>
                {a.bottleneck ? CONF_LABEL[a.bottleneck.primary_confidence] : '—'} · 显存峰值 {fmt(a.best.peak_mib, ' MiB', 0)}
              </small>
            </div>
          </section>

          <Diagnosis analysis={a} profile={p} run={run} />
        </>
      )}

      {!run && (
        <section className="card empty">
          <p>暂无该显卡的单卡实验记录</p>
          <a className="btn" href="#benchmark/E002">前往基准测试 →</a>
        </section>
      )}

      {/* Symmetric Layer 2: 4-Topic Switcher */}
      <div className="topic-bar" role="tablist" aria-label="GPU 分析专题">
        <div className="topic-pills">
          {([
            ['roofline', '① Roofline 模型'],
            ['microbench', '② 带宽、算力、缓存与 PCIe'],
            ['scaling', '③ Batch 与并发压测'],
            ['arch', '④ 实时监控、架构与回归'],
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="tab"
              aria-selected={topic === key}
              className={topic === key ? 'on' : ''}
              onClick={() => setTopic(key)}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className={'topic-all-btn' + (topic === 'all' ? ' on' : '')}
          onClick={() => setTopic(topic === 'all' ? 'roofline' : 'all')}
        >
          {topic === 'all' ? '收起为分页视图' : '展开全部专题'}
        </button>
      </div>

      {/* Topic 1: Multi-Precision Roofline */}
      {(topic === 'roofline' || topic === 'all') && (
        p ? <Roofline profile={p} analysis={a} />
          : <div className="card empty">运行 CUDA 硬件微基准后即可绘制多精度 GPU Roofline 模型。</div>
      )}

      {/* Topic 2: Hardware Microbenchmarks (VRAM BW + Compute + Cache + PCIe) */}
      {(topic === 'microbench' || topic === 'all') && (
        p ? <Microbench profile={p} device={device} />
          : <div className="card empty">运行 CUDA 硬件微基准后展示显存带宽、多精度算力、缓存层级与 PCIe 传输。</div>
      )}

      {/* Topic 3: Batch & Concurrency Scaling */}
      {(topic === 'scaling' || topic === 'all') && (
        renderScaling(run)
      )}

      {/* Topic 4: Live Telemetry + Architecture + Energy + Compare */}
      {(topic === 'arch' || topic === 'all') && (
        <>
          {device && <Telemetry key={uuid} sample={sample} />}
          {(device || p) && <Architecture profile={p} device={device} />}
          {a && <Energy row={a.best} />}
          <Compare profiles={state.profiles} runs={single.filter((r) => best(r))} />
        </>
      )}
    </div>
  )
}

function Diagnosis({ analysis: a, profile: p, run }: { analysis: GpuAnalysis; profile?: GpuProfile; run: GpuRun }) {
  const bn = a.bottleneck
  const [selectedDim, setSelectedDim] = useState<string>('')
  const dims = bn?.dimensions ?? []
  const focused = dims.find((d) => d.type === selectedDim)
    ?? dims.find((d) => d.status === 'primary')
    ?? dims[0]
  const theory = a.theoretical_bw_gbs ?? p?.summary.theoretical_bw_gbs
  const read = p?.summary.measured_read_gbs
  const ratio = theory && read ? read * 100 / theory : null
  const fp16 = p?.summary.peak_fp16_tflops
  const fp32 = p?.summary.peak_fp32_tflops

  return (
    <section className="profiler-hero">
      <div className="card pad">
        <div className="row space wrap">
          <h2 className="row"><ShieldAlert size={18} className="accent-icon" />GPU 性能瓶颈诊断 <MetricHelp id="gpu_bottlenecks" /></h2>
          {bn && (
            <div className="row wrap">
              <span className="tag primary-bn">{bn.primary_label}</span>
              <span className="tag">{CONF_LABEL[bn.primary_confidence] || bn.primary_confidence}</span>
            </div>
          )}
        </div>
        <p>{modelName(run.model)} · {run.backend} · Batch {a.best.batch} · {run.threads} 线程 · {gpuWorkloadText(run)} · {date(run.started)}</p>

        {dims.length > 0 && (
          <>
            <div className="bn-matrix section-gap" role="list" aria-label="8 维度 GPU 瓶颈检查">
              {dims.map((d) => (
                <button
                  key={d.type}
                  type="button"
                  className={`bn-pill status-${d.status}${focused?.type === d.type ? ' selected' : ''}`}
                  onClick={() => setSelectedDim(d.type)}
                >
                  <span className="bn-dot" />
                  <span className="bn-name">{d.label}</span>
                  <small>{STATUS_LABEL[d.status]}</small>
                </button>
              ))}
            </div>
            {focused && (
              <div className={`insight-item sev-${focused.status === 'primary' || focused.status === 'secondary' ? 'warn' : 'info'} section-gap`}>
                <div className="row space wrap">
                  <b>{focused.label} · {STATUS_LABEL[focused.status]}</b>
                  <small>{CONF_LABEL[focused.confidence] || focused.confidence}</small>
                </div>
                <p><strong>证据：</strong>{focused.evidence}</p>
                <p><strong>建议：</strong>{focused.recommendation}</p>
              </div>
            )}
          </>
        )}

        {a.insights.length > 0 && (
          <div className="insights-list">
            {a.insights.filter((i) => !i.title.startsWith('主瓶颈')).slice(0, 3).map((item, i) => (
              <div key={i} className={'insight-item sev-' + item.severity}>
                <b>{item.title}</b><p>{item.detail}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card pad">
        <div className="row space wrap">
          <h2 className="row">GPU 理论上限 vs 实测性能 <MetricHelp id="attainment" /></h2>
          <Gauge size={18} className="accent-icon" />
        </div>
        <div className="ceiling-rows">
          <div><span>理论显存带宽</span><b>{fmt(theory, ' GB/s')}</b></div>
          <div>
            <span>实测显存带宽</span>
            <b>{fmt(read, ' GB/s')}</b>
            {ratio != null && <small>理论带宽的 {fmt(ratio, '%')}</small>}
          </div>
          <div>
            <span>模型活跃权重</span>
            <b>{size(a.active_weight_bytes)}</b>
            <small>每 Token 约读 {size(a.bytes_per_token)}</small>
          </div>
          <div>
            <span>参考算力 (FP16 / FP32)</span>
            <b>{fp16 != null ? fmt(fp16, ' TFLOP/s', 1) : fmt(fp32, ' TFLOP/s', 1)}</b>
            {fp16 != null && fp32 != null && <small>FP32 {fp32.toFixed(1)} TFLOP/s</small>}
          </div>
          <div>
            <span>估算生成速度上限</span>
            <b>{fmt(a.estimated_tps, ' t/s')}</b>
            {a.theoretical_tps != null && <small>按理论显存带宽 {fmt(a.theoretical_tps, ' t/s')}</small>}
          </div>
          <div className="highlight-row">
            <span>实际生成速度</span>
            <strong>{fmt(a.actual_tps, ' t/s', 2)}</strong>
            <small>等效带宽 {fmt(a.effective_bw_gbs, ' GB/s')}</small>
          </div>
        </div>
        {a.attainment_pct != null && (
          <div className="attainment-box">
            <div className="row space">
              <span>估算上限达成率</span>
              <strong>{fmt(a.attainment_pct, '%')}</strong>
            </div>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: Math.min(100, a.attainment_pct) + '%' }} />
            </div>
          </div>
        )}
      </div>
    </section>
  )
}

function Energy({ row }: { row: GpuRow }) {
  const [tariff, setTariff] = useState('0.8')
  const [rental, setRental] = useState('2.5')
  const perToken = row.tokens_per_j ? 1 / row.tokens_per_j : null
  const cost = tariff.trim() && +tariff >= 0 && perToken ? +tariff * perToken / 3.6 : null
  const rent = rental.trim() && +rental >= 0 && row.decode ? +rental * 1e6 / (row.decode * 3600) : null
  return (
    <section className="card pad">
      <div className="row space wrap">
        <h2 className="row">能效与推理成本分析 <MetricHelp id="energy_cost" /></h2>
        <span className="tag">GPU 整卡口径</span>
      </div>
      <div className="cache-tiers gpu-metrics">
        {[
          ['平均功耗', fmt(row.avg_power_w, ' W')],
          ['峰值功耗', fmt(row.peak_power_w, ' W')],
          ['能效比', fmt(row.tokens_per_j, ' Token/J', 3)],
          ['单 Token 能耗', fmt(perToken, ' J/Token', 3)],
        ].map(([label, value]) => (
          <div className="cache-tier" key={label}><small>{label}</small><strong>{value}</strong></div>
        ))}
      </div>
      {!perToken && <small>未采集到有效功耗读数</small>}
      <div className="gpu-cost section-gap">
        <label>
          <span>电价（元 / 度）
            <span className="preset-links">
              {['0.6', '0.8', '1.2'].map((v) => (
                <button key={v} type="button" className="mini-chip" onClick={() => setTariff(v)}>￥{v}</button>
              ))}
            </span>
          </span>
          <input type="number" min="0" step="any" placeholder="输入电价" disabled={!perToken}
            value={tariff} onChange={(e) => setTariff(e.target.value)} />
          <small>每百万 Token 电费</small><b>{fmt(cost, ' 元', 3)}</b>
        </label>
        <label>
          <span>服务器租金（元 / 小时）
            <span className="preset-links">
              {['2.0', '5.0', '12.0'].map((v) => (
                <button key={v} type="button" className="mini-chip" onClick={() => setRental(v)}>￥{v}</button>
              ))}
            </span>
          </span>
          <input type="number" min="0" step="any" placeholder="输入租金"
            value={rental} onChange={(e) => setRental(e.target.value)} />
          <small>每百万输出 Token 租金</small><b>{fmt(rent, ' 元', 2)}</b>
        </label>
      </div>
    </section>
  )
}

type Metric = [string, number | null | undefined, number | null | undefined]
function Compare({ profiles, runs }: { profiles: GpuProfile[]; runs: GpuRun[] }) {
  const [mode, setMode] = useState<'hardware' | 'inference'>()
  const [base, setBase] = useState('')
  const [target, setTarget] = useState('')
  const hardware = mode ? mode === 'hardware' : profiles.length >= 2 || runs.length < 2
  const options = hardware
    ? profiles.map((p) => ({ id: p.id, label: p.device.name + ' · ' + labelSnapshot(p) }))
    : runs.map((r) => ({ id: r.id, label: r.device_name + ' · ' + labelRun(r) }))
  const selected = options.find((o) => o.id === target) ?? options[0]
  const baseline = options.find((o) => o.id === base && o.id !== selected?.id)
    ?? options.find((o) => o.id !== selected?.id)
  const metrics: Metric[] = []
  let hint = ''
  if (selected && baseline && hardware) {
    const a = profiles.find((p) => p.id === baseline.id)!
    const b = profiles.find((p) => p.id === selected.id)!
    if (a.mode !== b.mode) hint = '快速与完整测试的规模不同，峰值仅供参考。'
    metrics.push(
      ['显存持续读 (GB/s)', a.summary.measured_read_gbs, b.summary.measured_read_gbs],
      ['FP32 (TFLOP/s)', a.summary.peak_fp32_tflops, b.summary.peak_fp32_tflops],
      ['FP16 (TFLOP/s)', a.summary.peak_fp16_tflops, b.summary.peak_fp16_tflops],
      ['INT8 (TOPS)', a.summary.peak_int8_tops, b.summary.peak_int8_tops],
      ['主机 → GPU (GB/s)', a.pcie?.h2d_gbs, b.pcie?.h2d_gbs],
      ['GPU → 主机 (GB/s)', a.pcie?.d2h_gbs, b.pcie?.d2h_gbs],
    )
  } else if (selected && baseline) {
    const x = runs.find((r) => r.id === baseline.id)!
    const y = runs.find((r) => r.id === selected.id)!
    const a = best(x)!, b = best(y)!
    const changes = [
      x.model !== y.model && '模型', x.backend !== y.backend && '后端', x.threads !== y.threads && '线程数',
      a.batch !== b.batch && 'Batch', a.layers !== b.layers && '卸载层数',
    ].filter(Boolean)
    if (changes.length) hint = '两次实验的' + changes.join('、') + '不同，请结合配置解读。'
    metrics.push(
      ['输入处理 (t/s)', a.prefill, b.prefill], ['文本生成 (t/s)', a.decode, b.decode],
      ['峰值显存 (MiB)', a.peak_mib, b.peak_mib], ['平均功耗 (W)', a.avg_power_w, b.avg_power_w],
      ['能效 (Token/J)', a.tokens_per_j, b.tokens_per_j],
    )
  }
  return (
    <section className="card pad">
      <div className="row space wrap">
        <h2 className="row"><GitCompareArrows size={18} className="accent-icon" />GPU 横向对比与回归分析</h2>
        <div className="switch">
          <button aria-pressed={hardware} className={hardware ? 'on' : ''} onClick={() => setMode('hardware')}>硬件快照</button>
          <button aria-pressed={!hardware} className={!hardware ? 'on' : ''} onClick={() => setMode('inference')}>单卡实验</button>
        </div>
      </div>
      {baseline ? <>
        <div className="diff-pickers row wrap">
          <select aria-label="基准记录" title={baseline.label} value={baseline.id} onChange={(e) => setBase(e.target.value)}>
            {options.filter((o) => o.id !== selected.id).map((o) => <option key={o.id} value={o.id}>基准 · {o.label}</option>)}
          </select>
          <select aria-label="对比记录" title={selected.label} value={selected.id} onChange={(e) => setTarget(e.target.value)}>
            {options.map((o) => <option key={o.id} value={o.id}>对比 · {o.label}</option>)}
          </select>
        </div>
        {hint && <p className="gpu-warn">{hint}</p>}
        <div className="scroll">
          <table className="mini-table">
            <thead><tr><th>指标</th><th>基准</th><th>对比</th><th>变化</th></tr></thead>
            <tbody>{metrics.map(([label, a, b]) => {
              const delta = a && b != null ? (b / a - 1) * 100 : null
              return <tr key={label}><td>{label}</td><td>{fmt(a, '', 2)}</td><td>{fmt(b, '', 2)}</td>
                <td>{delta != null && delta > 0 ? '+' : ''}{fmt(delta, '%')}</td></tr>
            })}</tbody>
          </table>
        </div>
      </> : <p>至少需要两份{hardware ? '硬件快照' : '成功的单卡实验记录'}即可进行回归对比。</p>}
    </section>
  )
}
