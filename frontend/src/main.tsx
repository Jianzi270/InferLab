import { useEffect, useState, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowRight,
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
  PanelLeft,
  Play,
  RefreshCw,
  X,
  Zap,
} from 'lucide-react'
import { api, active, date, gib, modelName, type Experiment, type Hardware, type State } from './api'
import { Performance } from './Charts'
import { History, Report } from './Report'
import { Bench, Library, Queue, type Preset } from './Bench'
import './style.css'

const nav = [
  ['home', '性能概览', LayoutDashboard],
  ['hardware', '硬件信息', Cpu],
  ['models', '模型库', Box],
  ['benchmark', '基准测试', Gauge],
  ['queue', '任务队列', ListVideo],
  ['history', '实验历史', HistoryIcon],
] as const
const goto = (page: string) => {
  location.hash = page
}
const openReport = (id: string) => goto('report/' + encodeURIComponent(id))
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

function Machine({ h, bench }: { h: Hardware; bench: string | null }) {
  return (
    <>
      <Cards h={h} />
      <div className="card pad details">
        <h2>本机环境</h2>
        <dl>
          <dt>CPU</dt>
          <dd>{h.cpu}</dd>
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
          <dt>llama-bench</dt>
          <dd>{bench || '未找到，请设置 INFERLAB_BENCH'}</dd>
        </dl>
      </div>
      <div className="card pad details">
        <h2>图形设备</h2>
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
        <p>当前基准测试使用 CPU，GPU 不参与推理。</p>
      </div>
    </>
  )
}

function App() {
  const [route, setRoute] = useState(location.hash.slice(1) || 'home')
  const [page, id] = route.split('/')
  const [data, setData] = useState<State>(empty)
  const [hw, hardware] = useState<Hardware>()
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
      hardware(await api<Hardware>('hardware' + (force ? '?refresh=true' : '')))
      warn('')
    } catch {
      warn('硬件检测失败，请刷新重试。')
    } finally {
      load(false)
    }
  }
  useEffect(() => {
    const handle = () => {
      setRoute(location.hash.slice(1) || 'home')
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
    const timer = window.setInterval(sync, tasks.length ? 1300 : 12000)
    return () => clearInterval(timer)
  }, [tasks.length])
  const max = hw?.logical_threads || 8
  const defaults = {
    model: data.models[0]?.path || '',
    threads: [1, 2, 4, 8].filter((t) => t <= max),
    repeats: 5,
  }
  function run(p?: Preset) {
    prefill(p)
    goto('benchmark')
  }
  function rerun(e: Experiment) {
    run({ model: e.model, threads: e.threads, repeats: e.repeats })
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
          {nav.map(([key, label, Icon], index) => (
            <div key={key}>
              {(index === 0 || index === 3) && (
                <div className="nav-label">{index === 0 ? '工作台' : '实验管理'}</div>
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
              <h1>{current?.[1]}</h1>
              {['home', 'queue', 'history'].includes(page) && start}
              {page === 'hardware' && (
                <button disabled={busy} onClick={() => detect(true)}>
                  <RefreshCw size={16} />
                  重新检测
                </button>
              )}
              {page === 'benchmark' && <span className="tag">E001 · CPU</span>}
            </div>
          )}
          {tasks.length > 0 && page !== 'queue' && (
            <button className="banner row" onClick={() => goto('queue')}>
              <Zap size={17} />
              {tasks.length} 个任务 · 已完成 {tasks[0].done} / {tasks[0].total} 次 <span>查看队列 →</span>
            </button>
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
              <History items={data.history.slice(0, 4)} open={openReport} compact />
            </>
          )}
          {page === 'hardware' && hw && <Machine h={hw} bench={data.bench} />}
          {page === 'models' && (
            <Library
              data={data}
              select={(model) => {
                sync()
                run({ ...defaults, model })
              }}
            />
          )}
          {page === 'benchmark' && ready && (
            <Bench
              key={JSON.stringify(preset) || 'new'}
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
          {page === 'queue' && <Queue jobs={data.jobs} open={openReport} refresh={sync} />}
          {page === 'history' && <History items={data.history} open={openReport} />}
          {page === 'report' && id && <Report key={id} id={decodeURIComponent(id)} rerun={rerun} />}
        </article>
      </main>
    </div>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
