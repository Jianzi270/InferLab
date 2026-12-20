import { useEffect, useState, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import {
  Activity,
  ArrowRight,
  BookOpen,
  Box,
  ChartColumn,
  ChevronRight,
  CircuitBoard,
  Cpu,
  Database,
  Gauge,
  History as HistoryIcon,
  LayoutDashboard,
  ListVideo,
  MemoryStick,
  Monitor,
  ScanSearch,
  PanelLeft,
  Play,
  RefreshCw,
  Rocket,
  SlidersHorizontal,
  Trophy,
  X,
  Zap,
} from 'lucide-react'
import {
  api,
  active,
  cacheFmt,
  date,
  gib,
  modelName,
  type Capabilities,
  type Experiment,
  type Hardware,
  type ProfileAnalysis,
  type State,
} from './api'
import { Performance } from './Charts'
import { History, Report } from './Report'
import { Library, Queue, type Preset } from './Bench'
import { BenchmarkCenter, BenchmarkRecord } from './BenchmarkCenter'
import { AnalysisWorkspace } from './AnalysisWorkspace'
import './style.css'
import { Optimizer } from './Optimizer'
import { Fit } from './Fit'
import { Leaderboard } from './Leaderboard'
import { ServerSetup } from './ServerSetup'
import { MetricDocsPage } from './MetricDocs'

const nav = [
  ['autopilot', '服务器自检', Rocket],
  ['fit', '模型适配', ScanSearch],
  ['home', '性能概览', LayoutDashboard],
  ['hardware', '硬件信息', Cpu],
  ['models', '模型库', Box],
  ['benchmark', '基准测试', Gauge],
  ['profiler', '性能分析', Activity],
  ['optimizer', '自动调优', SlidersHorizontal],
  ['leaderboard', '排行榜', Trophy],
  ['queue', '任务队列', ListVideo],
  ['history', '实验历史', HistoryIcon],
  ['docs', '指标文档', BookOpen],
] as const
const goto = (page: string) => {
  location.hash = page
}
const openReport = (id: string) => goto('report/' + encodeURIComponent(id))
const openProfiler = (id?: string) => goto(id ? 'profiler/' + encodeURIComponent(id) : 'profiler')
const empty: State = { bench: null, models: [], history: [], jobs: [] }

function Cards({ h }: { h?: Hardware }) {
  const gpu = h?.gpus[0]
  const cards = [
    [
      Cpu,
      '处理器',
      'CPU',
      h?.cpu?.replace(/^\d+th Gen /, '').replace('Intel(R) Core(TM)', 'Intel Core'),
      h ? (h.physical_cores || '—') + ' 核 · ' + h.logical_threads + ' 线程' : '',
    ],
    [
      CircuitBoard,
      '显卡',
      'GPU',
      gpu?.name.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', ''),
      gpu?.name.includes('NVIDIA')
        ? 'NVIDIA GeForce' + (gpu.name.includes('Laptop') ? ' · Laptop' : '')
        : gpu?.source,
    ],
    [
      MemoryStick,
      '系统内存',
      'RAM',
      gib(h?.memory_bytes ?? null),
      h ? '可用 ' + gib(h.available_bytes) : '',
    ],
    [
      Database,
      '显存',
      'VRAM',
      gib(gpu?.vram_bytes ?? null),
      gpu?.source ? '来源 · ' + gpu.source : '未取得显存信息',
    ],
  ] as const
  return (
    <div className="device-grid">
      {cards.map(([Icon, label, en, value, sub]) => (
        <div className="card device" key={en}>
          <div className="row">
            <div className="tile">
              <Icon size={19} />
            </div>
            {label}
            <span>{en}</span>
          </div>
          <h3 title={value}>{h ? value || '未知' : '检测中…'}</h3>
          <small>{h ? sub || '未知' : '请稍候'}</small>
        </div>
      ))}
    </div>
  )
}

function Machine({ h, bench, caps }: { h: Hardware; bench: string | null; caps?: Capabilities }) {
  const flags = h.simd?.flags || {}
  const enabledSimd = Object.entries(flags)
    .filter(([, on]) => on)
    .map(([k]) => k)
  return (
    <>
      <Cards h={h} />
      <div className="card pad details">
        <h2>本机环境与指令集</h2>
        <dl>
          <dt>CPU</dt>
          <dd>{h.cpu}</dd>
          <dt>核心拓扑</dt>
          <dd>
            {h.topology?.hybrid
              ? h.topology.core_classes
                  .map(
                    (c, i) => `${i === 0 ? '性能核' : '能效核'} ${c.physical_cores}C/${c.logical_threads}T`,
                  )
                  .join(' + ')
              : `${h.physical_cores || '—'} 物理核 · ${h.logical_threads} 逻辑线程`}
          </dd>
          <dt>SIMD 指令集</dt>
          <dd>
            {enabledSimd.length ? `${enabledSimd.join(' · ')}（${h.simd?.simd_width_bits}-bit）` : '未知'}
          </dd>
          <dt>架构</dt>
          <dd>{h.machine}</dd>
          <dt>操作系统</dt>
          <dd>{h.os}</dd>
          <dt>供电</dt>
          <dd>{h.ac_power == null ? '未知' : h.ac_power ? '已接通电源' : '使用电池'}</dd>
          <dt>电源方案</dt>
          <dd>{h.power_plan || '未知'}</dd>
          <dt>Python</dt>
          <dd>{h.python}</dd>
        </dl>
      </div>
      {h.memory_spec && (
        <div className="card pad details">
          <div className="row space wrap">
            <h2>内存规格与理论带宽</h2>
            <span className="tag completed">估算峰值 {h.memory_spec.theoretical_bandwidth_gbs} GB/s</span>
          </div>
          <dl>
            <dt>内存配置</dt>
            <dd>
              {h.memory_spec.type}-{h.memory_spec.speed_mts} · {h.memory_spec.dimm_count} 条 ·{' '}
              {h.memory_spec.channels} 通道
            </dd>
            <dt>带宽估算公式</dt>
            <dd>{h.memory_spec.formula}</dd>
            {h.memory_spec.modules.map((m, i) => (
              <div className="contents-row" key={i}>
                <dt>插槽 {i + 1}</dt>
                <dd>
                  {m.manufacturer || '未知厂商'} · {gib(m.capacity_bytes)} · {m.type || 'DRAM'}-
                  {m.speed_mts || '—'}
                  {m.locator ? ` · ${m.locator}` : ''}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      )}
      {h.topology && h.topology.caches.length > 0 && (
        <div className="card pad details">
          <h2>处理器缓存层级</h2>
          <table className="mini-table">
            <thead>
              <tr>
                <th>层级</th>
                <th>类型</th>
                <th>单实例容量</th>
                <th>实例数</th>
                <th>缓存行</th>
              </tr>
            </thead>
            <tbody>
              {h.topology.caches.map((c, i) => (
                <tr key={i}>
                  <td>L{c.level}</td>
                  <td>{c.type === 'data' ? '数据' : c.type === 'instruction' ? '指令' : '统一'}</td>
                  <td>
                    <b>{cacheFmt(c.size_bytes)}</b>
                  </td>
                  <td>× {c.instances}</td>
                  <td>{c.line_size} B</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="card pad details">
        <div className="row space wrap">
          <h2>推理后端与图形设备</h2>
          <span className={'tag ' + (caps?.gpu_offload_supported ? 'completed' : '')}>
            {caps?.gpu_offload_supported ? '支持 GPU 卸载' : bench ? 'CPU 后端就绪' : '后端未配置'}
          </span>
        </div>
        <dl>
          <dt>llama-bench</dt>
          <dd>{bench || '未找到，请设置 INFERLAB_BENCH'}</dd>
          <dt>已加载后端</dt>
          <dd>{caps?.loaded_backends.length ? caps.loaded_backends.join(' · ') : '—'}</dd>
          <dt>CPU 向量内核</dt>
          <dd>{caps?.active_cpu_dll || '—'}</dd>
          <dt>GPU 卸载设备</dt>
          <dd>{caps?.gpu_devices.length ? caps.gpu_devices.join(' · ') : '无（当前仅 CPU）'}</dd>
        </dl>
        {h.gpus.length ? (
          h.gpus.map((gpu, i) => (
            <dl key={i}>
              <dt>GPU {i + 1}</dt>
              <dd>{gpu.name}</dd>
              <dt>显存</dt>
              <dd>
                {gib(gpu.vram_bytes)} · {gpu.source}
              </dd>
            </dl>
          ))
        ) : (
          <p>未检测到显卡信息。</p>
        )}
        <p>
          {caps?.gpu_hint ||
            '当前基准测试使用 CPU；放入 CUDA/Vulkan 版 llama-bench 后自动检测 GPU 卸载能力。'}
        </p>
      </div>
    </>
  )
}

function OverviewBottleneck({ expId, open }: { expId: string; open: () => void }) {
  const [diag, setDiag] = useState<ProfileAnalysis | null>(null)
  useEffect(() => {
    let live = true
    api<ProfileAnalysis>('profiler/analyze/' + encodeURIComponent(expId))
      .then((res) => {
        if (live) setDiag(res)
      })
      .catch(() => {
        if (live) setDiag(null)
      })
    return () => {
      live = false
    }
  }, [expId])
  if (!diag) return null
  const c = diag.ceiling_comparison
  const b = diag.bottleneck
  return (
    <div className="card pad overview-diag row space wrap">
      <div className="diag-meta">
        <div className="row wrap">
          <span className={'tag bottleneck-' + b.primary_code}>{b.primary_label}</span>
          {c.decode_ceiling_attainment_pct != null && (
            <small>
              生成速度达带宽估算上限的 <b>{c.decode_ceiling_attainment_pct.toFixed(1)}%</b>（实测带宽{' '}
              {c.measured_bw_gbs} GB/s · 估算上限 {c.estimated_decode_ceiling_tps} t/s）
            </small>
          )}
          {c.prefill_latency_ms != null && (
            <small>
              {diag.workload?.prompt ?? 512} tok Prefill 耗时 <b>{c.prefill_latency_ms.toFixed(0)} ms</b>
            </small>
          )}
        </div>
        <p>{b.decode_diagnosis}</p>
      </div>
      <button onClick={open}>
        <Activity size={15} />
        查看 Roofline 与性能分析
      </button>
    </div>
  )
}

function App() {
  const [route, setRoute] = useState(location.hash.slice(1) || 'fit')
  const [page, id, focus] = route.split('/')
  const comparing = page === 'history' && id === 'compare'
  const [data, setData] = useState<State & { tuning?: string | null; profiling?: boolean; gpu_job?: string }>(empty)
  const [hw, hardware] = useState<Hardware>()
  const [caps, setCaps] = useState<Capabilities>()
  const [busy, load] = useState(false)
  const [error, fail] = useState('')
  const [hwError, warn] = useState('')
  const [preset, prefill] = useState<Preset>()
  const [selected, select] = useState('')
  const [menu, show] = useState(false)
  const [ready, loaded] = useState(false)
  const serial = useRef(0)
  const tasks = data.jobs.filter((j) => active(j.status))
  const completed = data.history.filter((e) => e.status === 'completed' && e.summary.length)
  const exp = completed.find((e) => e.id === selected) ?? completed[0]
  const target = page === 'profiler' ? (id ? completed.find((e) => e.id === id) : completed[0]) : exp
  const current = nav.find((n) => n[0] === page)
  async function sync() {
    const token = ++serial.current
    try {
      const result = await api<State>('state')
      if (token === serial.current) {
        setData(result)
        fail('')
        loaded(true)
      }
    } catch {
      fail('无法连接本机服务，请确认 InferLab 已启动。')
    }
  }
  async function detect(force = false) {
    load(true)
    try {
      const qs = force ? '?refresh=true' : ''
      const [hRes, cRes] = await Promise.all([
        api<Hardware>('hardware' + qs),
        api<Capabilities>('capabilities' + qs).catch(() => undefined),
      ])
      hardware(hRes)
      setCaps(cRes)
      warn(cRes ? '' : '推理后端检测失败，请刷新重试。')
    } catch {
      warn('硬件或推理后端检测失败，请刷新重试。')
    } finally {
      load(false)
    }
  }
  useEffect(() => {
    const handle = () => {
      setRoute(location.hash.slice(1) || 'fit')
      show(false)
      window.scrollTo(0, 0)
      sync()
    }
    window.addEventListener('hashchange', handle)
    sync()
    detect()
    return () => window.removeEventListener('hashchange', handle)
  }, [])
  useEffect(() => {
    const timer = window.setInterval(
      sync,
      tasks.length || data.tuning || data.profiling || data.fitting || data.autopiloting || (data.downloading?.length || 0) > 0
        ? 1600
        : 12000,
    )
    return () => clearInterval(timer)
  }, [tasks.length, data.tuning, data.profiling, data.fitting, data.autopiloting, data.downloading?.length])
  const max = hw?.logical_threads || 8
  const defaults = {
    model: data.models[0]?.path || '',
    threads: [1, 2, 4, 8].filter((t) => t <= max),
    repeats: 5,
  }
  function run(p?: Preset) {
    prefill(p)
    goto(p ? 'benchmark/E001' : 'benchmark')
  }
  function rerun(e: Experiment) {
    run({ model: e.model, threads: e.threads, repeats: e.repeats, workload: e.workload })
  }
  const start = (
    <button className="primary" onClick={() => run()}>
      <Play size={16} fill="currentColor" />
      新建测试
    </button>
  )
  return (
    <div className={menu ? 'shell show' : 'shell'}>
      {menu && <div className="shade" onClick={() => show(false)} />}
      <aside>
        <div className="brand row">
          <img src="/mark.svg" alt="" />
          <b>
            Infer<span>Lab</span>
          </b>
          <button className="mobile icon" onClick={() => show(false)} aria-label="关闭菜单">
            <X />
          </button>
        </div>
        <nav>
          {nav.map(([key, label, Icon]) => (
            <div key={key}>
              {(key === 'autopilot' || key === 'benchmark') && (
                <div className="nav-label">{key === 'autopilot' ? '工作台' : '实验管理'}</div>
              )}
              <a
                href={'#' + key}
                onClick={() => {
                  show(false)
                  if (key === 'benchmark') prefill(undefined)
                }}
                className={(page === 'report' ? 'history' : page) === key ? 'selected' : ''}
              >
                <Icon size={19} />
                {label}
                {key === 'queue' && tasks.length > 0 && <em>{tasks.length}</em>}
              </a>
            </div>
          ))}
        </nav>
        <div className="side-bottom">
          <div className="side-grid">
            <svg viewBox="0 0 220 110" aria-hidden="true">
              {Array.from({ length: 13 }, (_, i) => (
                <path
                  key={i}
                  d={
                    'M-10 ' +
                    (8 + 7 * i) +
                    ' C 45 ' +
                    (12 + i * 8) +
                    ', 64 ' +
                    (139 - i * 6) +
                    ', 123 ' +
                    (62 - i * 3) +
                    ' S 197 ' +
                    (4 + i * 9) +
                    ', 240 ' +
                    (55 + i * 5)
                  }
                />
              ))}
            </svg>
          </div>
          <div className="row device-status">
            <Monitor size={19} />
            <div>
              <b>本地工作站</b>
              <small>
                {hw?.os.split('-').slice(0, 2).join(' ') || '本机'} · {hw?.machine}
              </small>
            </div>
          </div>
        </div>
      </aside>
      <main>
        <header className="row space">
          <div className="row">
            <button aria-label="打开菜单" className="mobile icon" onClick={() => show(true)}>
              <PanelLeft size={20} />
            </button>
            <span>{page === 'report' ? <a href="#history">实验历史</a> : '本地 AI 实验室'}</span>
            <ChevronRight size={14} />
            <b>{current?.[1] || '实验报告'}</b>
          </div>
          <div className="row">
            <span className={'connection ' + (data.bench && !error ? 'ok' : '')}>
              <i />
              {error ? '服务离线' : !ready ? '连接中' : data.bench ? 'llama.cpp 已就绪' : '后端未配置'}
            </span>
            <button
              className="icon"
              disabled={busy}
              title="刷新本机数据"
              aria-label="刷新本机数据"
              onClick={() => {
                sync()
                detect(true)
              }}
            >
              <RefreshCw className={busy ? 'spin' : ''} size={17} />
            </button>
          </div>
        </header>
        <article>
          {(error || hwError) && <div className="error">{error || hwError}</div>}
          {page !== 'report' && (
            <div className="heading row space">
              <h1>{comparing ? '多实验对照分析' : current?.[1]}</h1>
              {page === 'fit' && (
                <div className="row">
                  {id && <a className="btn" href="#fit"><ScanSearch size={16} />候选模型</a>}
                  {id !== 'history' && <a className="btn" href="#fit/history"><HistoryIcon size={16} />实测记录</a>}
                </div>
              )}
              {comparing && <a className="btn" href="#history"><HistoryIcon size={16} />调整选择</a>}
              {!comparing && ['home', 'queue', 'history', 'profiler'].includes(page) && (
                <div className="row wrap">
                  {['home', 'profiler'].includes(page) && (
                    <button onClick={() => goto(target ? 'optimizer/' + target.id : 'optimizer')}>
                      <SlidersHorizontal size={16} />
                      自动调优
                    </button>
                  )}
                  {page === 'profiler' && (
                    <a className="btn" href="#docs">
                      <BookOpen size={16} />
                      指标文档
                    </a>
                  )}
                  {page !== 'profiler' && start}
                </div>
              )}
              {page === 'hardware' && (
                <button disabled={busy} onClick={() => detect(true)}>
                  <RefreshCw size={16} />
                  重新检测
                </button>
              )}
              {page === 'benchmark' && <div className="row wrap">
                <a className="btn" href="#queue"><ListVideo size={16}/>任务队列</a>
                <a className="btn" href="#history"><HistoryIcon size={16}/>实验历史</a>
              </div>}
            </div>
          )}
          {tasks.length > 0 && page !== 'queue' && (
            <button className="banner row" onClick={() => goto('queue')}>
              <Zap size={17} />
              {tasks.length} 个任务 · {tasks[0].code} 已完成 {tasks[0].done} / {tasks[0].total} <span>查看队列 →</span>
            </button>
          )}
          {data.tuning && page !== 'optimizer' && (
            <button className="banner row" onClick={() => goto('optimizer/' + data.tuning)}>
              <Zap size={17} />
              自动调优正在运行 <span>查看进度 →</span>
            </button>
          )}
          {data.profiling && page !== 'profiler' && (
            <button className="banner row" onClick={() => goto(data.gpu_job ? 'profiler/' +
              (['hybrid', 'multi'].includes(data.gpu_job) ? data.gpu_job : 'gpu') : 'profiler/cpu')}>
              <Activity size={17} />
              {data.gpu_job ? 'GPU 性能测试进行中' : '正在测量硬件性能'} <span>查看进度 →</span>
            </button>
          )}
          {data.fitting && !(page === 'fit' && id === data.fitting) && !data.autopiloting && (
            <button className="banner row" onClick={() => goto('fit/' + data.fitting)}>
              <ScanSearch size={17} />模型适配实测中 <span>查看进度 →</span>
            </button>
          )}
          {data.autopiloting && page !== 'autopilot' && (
            <button className="banner row" onClick={() => goto('autopilot')}>
              <Rocket size={17} />服务器一键自检进行中 <span>查看进度 →</span>
            </button>
          )}
          {page === 'autopilot' && (
            <ServerSetup
              blocked={!!tasks.length || !!data.profiling || !!data.tuning || !!data.fitting}
              activeId={data.autopiloting}
              refreshState={sync}
            />
          )}
          {page === 'fit' && ready && (hw || hwError) && (
            <Fit
              key={id || 'candidates'}
              id={id}
              data={data}
              hardware={hw}
              blocked={!!tasks.length || !!data.profiling || !!data.tuning || !!data.fitting || !!data.autopiloting}
              refresh={sync}
            />
          )}
          {page === 'fit' && !error && (!ready || !(hw || hwError)) && (
            <div className="card empty">正在检测本机环境…</div>
          )}
          {page === 'home' && (
            <>
              <Cards h={hw} />
              {exp ? (
                <>
                  <div className="row space section-title wrap">
                    <div className="row">
                      <h2>实验结果</h2>
                      <select
                        className="model-select"
                        aria-label="切换实验"
                        value={exp.id}
                        onChange={(e) => select(e.target.value)}
                      >
                        {completed.map((e) => (
                          <option key={e.id} value={e.id}>
                            {modelName(e.model)} · 每组 {e.repeats} 次
                            {completed.length > 1 ? ' · ' + date(e.started) : ''}
                          </option>
                        ))}
                      </select>
                    </div>
                    <button className="link" onClick={() => openReport(exp.id)}>
                      完整报告 <ArrowRight size={15} />
                    </button>
                  </div>
                  <Performance exp={exp} open={() => openReport(exp.id)} />
                  <OverviewBottleneck expId={exp.id} open={() => openProfiler(exp.id)} />
                </>
              ) : (
                <div className="card empty">
                  <ChartColumn size={32} />
                  <h3>{ready ? '暂无已完成的实验' : '正在加载实验…'}</h3>
                  {ready && <p>选择一个本地 GGUF 模型，比较不同线程数下的推理速度。</p>}
                </div>
              )}
              <div className="row space section-title">
                <h2>最近实验</h2>
                <a className="link row" href="#history">
                  全部历史 <ArrowRight size={15} />
                </a>
              </div>
              <History items={data.history.slice(0, 4)} extra={data.benchmarks} open={openReport} compact />
            </>
          )}
          {page === 'hardware' && hw && <Machine h={hw} bench={data.bench} caps={caps} />}
          {page === 'models' && (
            <Library
              data={data}
              select={(model) => {
                sync()
                prefill({ ...defaults, model })
                goto('benchmark')
              }}
            />
          )}
          {page === 'benchmark' && ready && !data.benchmarks && (
            <div className="error">当前服务仍是旧版本。请重新运行 Start-InferLab.cmd，在新版窗口打开基准测试。</div>
          )}
          {page === 'benchmark' && ready && !!data.benchmarks && (
            <BenchmarkCenter
              key={route + JSON.stringify(preset)}
              code={id}
              replay={focus}
              preset={preset || defaults}
              data={data}
              max={max}
              added={sync}
              submitted={() => {
                sync()
                goto('queue')
              }}
            />
          )}
          {page === 'profiler' && (
            <AnalysisWorkspace
              key={route}
              focus={focus}
              models={data.models}
              benchmarks={data.benchmarks}
              sync={sync}
              cpuBusy={!!data.profiling && !data.gpu_job}
              experiments={data.history}
              initialExpId={id ? decodeURIComponent(id) : undefined}
              hardware={hw}
              capabilities={caps}
              benchBusy={tasks.length > 0 || !!data.tuning || !!data.fitting || !!data.autopiloting}
            />
          )}
          {page === 'optimizer' && ready && (
            <Optimizer
              data={data}
              max={max}
              caps={caps}
              id={id}
              refresh={sync}
              blocked={!!tasks.length || !!data.profiling || !!data.fitting || !!data.autopiloting}
              running={data.tuning}
            />
          )}
          {page === 'leaderboard' && <Leaderboard experiments={data.history} />}
          {page === 'queue' && <Queue jobs={data.jobs} open={openReport} refresh={sync} />}
          {page === 'history' && ready && (
            <History items={data.history} extra={data.benchmarks} open={openReport}
              comparison={comparing ? focus ?? '' : undefined} />
          )}
          {page === 'docs' && <MetricDocsPage focusId={id ? decodeURIComponent(id) : undefined} />}
          {page === 'report' && id?.startsWith('GR-') && <BenchmarkRecord key={id} id={id} />}
          {page === 'report' && id && !id.startsWith('GR-') && (
            <Report
              key={id}
              id={decodeURIComponent(id)}
              rerun={rerun}
              analyze={() => openProfiler(decodeURIComponent(id))}
            />
          )}
        </article>
      </main>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
