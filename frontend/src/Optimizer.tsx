import { useEffect, useState } from 'react'
import { ArrowLeft, SlidersHorizontal, Zap } from 'lucide-react'
import { api, type Capabilities, date, file, type GgufInfo, modelName, size, type State } from './api'
import './optimizer.css'

import { TuneResults } from './TuneResults'
import {
  objectives,
  strategies,
  caches,
  statuses,
  type KV,
  type Strategy,
  type Settings,
  type Search,
  type Brief,
} from './tuning'
type Props = {
  data: State
  max: number
  caps?: Capabilities
  id?: string
  refresh: () => void
  blocked: boolean
  running?: string | null
}
const go = (id: string) => {
  location.hash = 'optimizer/' + id
}

const unique = (nums: number[]) => [...new Set(nums)]
const toggle = <T,>(a: T[], v: T) => (a.includes(v) ? a.filter((k) => k !== v) : [...a, v])
function choices<T extends number | string>(
  values: T[],
  selected: T[],
  change: (values: T[]) => void,
  label: (value: T) => string = String,
) {
  return (
    <div className="opt-choices row wrap">
      {values.map((v) => (
        <button key={v} aria-pressed={selected.includes(v)} onClick={() => change(toggle(selected, v))}>
          {label(v)}
        </button>
      ))}
    </div>
  )
}
function defaults(props: Props, model: string, layers: number): Settings {
  const { max, caps } = props
  const gpu = caps?.gpu_offload_supported && caps.supported_flags.device && layers
  const threads = unique([Math.min(8, max), Math.min(4, max), Math.min(12, max), max])
  return {
    models: [model],
    threads,
    batches: [512, 256],
    gpu_layers: gpu ? [0, layers + 1] : [0],
    caches: ['f16'],
    objective: 'decode',
    strategy: 'bayesian',
    budget: 8,
    repeats: 3,
    max_rss_mib: null,
    min_prefill: null,
    min_decode: null,
  }
}

function Setup({
  props,
  meta,
  initial,
  launch,
  waiting,
}: {
  props: Props
  meta: Record<string, GgufInfo>
  initial: Settings
  launch: (s: Settings) => void
  waiting: boolean
}) {
  const { max, caps, data, blocked } = props
  const [cfg, set] = useState(initial)
  const update = (p: Partial<Settings>) => set((old) => ({ ...old, ...p }))
  const [model] = cfg.models
  const info = meta[model]
  const layers = info?.n_layers || 0
  const gpu = caps?.gpu_offload_supported && caps.supported_flags.device
  const kv = ['flash_attn', 'cache_type_k', 'cache_type_v'].every((k) => caps?.supported_flags[k])
  const layersAvailable = unique([0, 8, 16, 24, layers + 1, ...cfg.gpu_layers])
    .filter((i) => i <= layers + 1)
    .sort((a, b) => a - b)
  const axes = [cfg.models, cfg.threads, cfg.batches, cfg.gpu_layers, cfg.caches]
  const space = axes.reduce((n, a) => n * a.length, 1)
  const count = Math.min(space, cfg.budget)
  const valid =
    space > 0 &&
    (space === 1 ? cfg.budget >= 1 : cfg.budget >= 2) &&
    cfg.budget <= 128 &&
    cfg.repeats >= 2 &&
    cfg.repeats <= 10 &&
    [cfg.budget, cfg.repeats].every(Number.isInteger) &&
    (cfg.max_rss_mib ?? 1) > 0 &&
    (cfg.min_prefill ?? 0) >= 0 &&
    (cfg.min_decode ?? 0) >= 0 &&
    cfg.models.every((p) => meta[p]) &&
    cfg.models.length <= 8 &&
    cfg.threads.length <= 64
  const ready = valid && !blocked && !waiting && !!data.bench && !!caps?.exists
  const compatible = (m: GgufInfo) =>
    !!m &&
    !!info &&
    m.name === info.name &&
    m.architecture === info.architecture &&
    m.total_params === info.total_params &&
    m.n_layers === info.n_layers &&
    m.embedding_length === info.embedding_length &&
    m.vocab_size === info.vocab_size &&
    m.head_count === info.head_count &&
    m.head_count_kv === info.head_count_kv
  return (
    <section className="bench-grid tune-form">
      <div className="card pad">
        <h2 className="row">
          <SlidersHorizontal size={19} />
          搜索范围
        </h2>
        <label>
          基准模型
          <select
            value={model}
            onChange={(e) => {
              const path = e.target.value
              update({
                models: [path],
                gpu_layers: defaults(props, path, meta[path]?.n_layers || 0).gpu_layers,
              })
            }}
          >
            {data.models.map((m) => (
              <option value={m.path} key={m.path}>
                {modelName(m.path)} · {size(m.bytes)}
              </option>
            ))}
          </select>
        </label>
        <div className="opt-field">
          <b>权重量化</b>
          <div className="opt-choices row wrap">
            {data.models
              .filter((m) => m.path === model || compatible(meta[m.path]))
              .map((m) => (
                <button
                  key={m.path}
                  disabled={model === m.path}
                  title={m.path}
                  aria-pressed={cfg.models.includes(m.path)}
                  onClick={() => update({ models: toggle(cfg.models, m.path) })}
                >
                  {meta[m.path]?.quant_type || file(m.path)}
                  {model === m.path ? ' · 基准' : ''}
                </button>
              ))}
          </div>
          <p>自动匹配同模型其他量化版本，支持跨量化联合搜索。</p>
        </div>
        <div className="opt-field">
          <b>CPU 线程数</b>
          {choices(
            Array.from({ length: max }, (_, i) => i + 1),
            cfg.threads,
            (v) => update({ threads: v }),
          )}
        </div>
        <div className="opt-field">
          <b>GPU 卸载层数</b>
          {gpu && layers ? (
            <>
              {choices(
                layersAvailable,
                cfg.gpu_layers,
                (v) => update({ gpu_layers: v }),
                (n) => (n === 0 ? '0 · CPU' : n === layers + 1 ? n + ' · 含输出层' : String(n)),
              )}
              <div className="row wrap">
                <small>{caps.gpu_devices[0]}</small>
                <select
                  aria-label="添加自定义卸载层数"
                  value=""
                  onChange={(e) =>
                    update({ gpu_layers: unique([...cfg.gpu_layers, Number(e.target.value)]) })
                  }
                >
                  <option value="" disabled>
                    添加层数
                  </option>
                  {Array.from({ length: Math.min(layers, 512) }, (_, i) => (
                    <option key={i} value={i + 1}>
                      {i + 1} 层
                    </option>
                  ))}
                </select>
              </div>
            </>
          ) : (
            <p>{caps?.gpu_hint || '当前仅测试 CPU。未检测到可用设备或模型层数。'}</p>
          )}
        </div>
        <div className="opt-field">
          <b>批大小 · Batch Size</b>
          {choices([64, 128, 256, 512, 1024, 2048], cfg.batches, (v) => update({ batches: v }))}
          <p>测试负载：512 token 输入 + 128 token 生成。</p>
        </div>
        <div className="opt-field">
          <b>KV 缓存精度</b>
          {choices<KV>(
            kv ? ['f16', 'q8_0', 'q4_0'] : ['f16'],
            cfg.caches,
            (v) => update({ caches: v }),
            (v) => caches[v],
          )}
          <p>
            {kv
              ? 'K 和 V 使用相同精度。量化缓存同时开启 Flash Attention。'
              : '当前后端不支持量化 KV 所需的全部参数。'}
          </p>
        </div>
      </div>
      <div className="card pad tune-side">
        <h2>优化目标</h2>
        {choices(
          Object.keys(objectives) as (keyof typeof objectives)[],
          [cfg.objective],
          (v) => {
            if (v.length) update({ objective: v[v.length - 1] })
          },
          (v) => objectives[v],
        )}
        {cfg.objective === 'balanced' && (
          <p>综合速度按 1 ÷ (512 / 输入速度 + 128 / 生成速度) 比较，单位为组/秒。</p>
        )}
        <div className="opt-field">
          <b>搜索策略</b>
          {choices<Strategy>(
            Object.keys(strategies) as Strategy[],
            [cfg.strategy || 'screen'],
            (v) => {
              if (v.length) update({ strategy: v[v.length - 1] })
            },
            (v) => strategies[v],
          )}
          <p>
            {(cfg.strategy || 'screen') === 'bayesian'
              ? '前若干组覆盖搜索空间，后续使用高斯过程代理模型（Matérn GP + Expected Improvement）自适应推荐高潜力配置，再进入交替复测。'
              : '按确定性拉丁覆盖与单因子对照顺序初筛，结果完全可逐次复现。'}
          </p>
        </div>
        <div className="opts2">
          <label>
            初筛上限
            <input
              type="number"
              min={space > 1 ? 2 : 1}
              max="128"
              value={cfg.budget || ''}
              onChange={(e) => update({ budget: +e.target.value })}
            />
          </label>
          <label>
            每组复测次数
            <input
              type="number"
              min="2"
              max="10"
              value={cfg.repeats || ''}
              onChange={(e) => update({ repeats: +e.target.value })}
            />
          </label>
        </div>
        <p>最多初筛 128 组。初筛前两名和合格基线另测 2–10 轮，按复测中位数排名。</p>
        <details className="limits" open>
          <summary>性能约束 · 可选</summary>
          <label>
            进程内存上限 (MiB)
            <input
              type="number"
              min="1"
              placeholder="不限"
              value={cfg.max_rss_mib ?? ''}
              onChange={(e) => update({ max_rss_mib: e.target.value ? +e.target.value : null })}
            />
          </label>
          <div className="opts2">
            <label>
              最低输入 (t/s)
              <input
                type="number"
                min="0"
                placeholder="不限"
                value={cfg.min_prefill ?? ''}
                onChange={(e) => update({ min_prefill: e.target.value ? +e.target.value : null })}
              />
            </label>
            <label>
              最低生成 (t/s)
              <input
                type="number"
                min="0"
                placeholder="不限"
                value={cfg.min_decode ?? ''}
                onChange={(e) => update({ min_decode: e.target.value ? +e.target.value : null })}
              />
            </label>
          </div>
          <p>不满足约束的配置会自动淘汰。</p>
        </details>
        <div className="tune-base">
          <b>
            初筛 {count} / {space} 组
          </b>
          {space > 0 && (
            <p>
              基线取每项首选值 · {info?.quant_type} · {cfg.threads[0]} 线程 · GPU {cfg.gpu_layers[0]} 层 ·
              批 {cfg.batches[0]} · {caches[cfg.caches[0]]}
            </p>
          )}
        </div>
        {!valid && <p className="warn">每项至少选一个值，检查模型是否可读、初筛上限和复测次数。</p>}
        {blocked && <p>已有实验正在运行，请等待其结束。</p>}
        {!data.bench && <p>请先配置 llama-bench 后端。</p>}
        <button className="primary" disabled={!ready} onClick={() => launch(cfg)}>
          <Zap size={17} />
          {waiting ? '正在准备…' : '开始自动调优'}
        </button>
      </div>
    </section>
  )
}

export function Optimizer(props: Props) {
  const { data, id, refresh, blocked, running, caps } = props
  const key = id?.startsWith('T-') ? id : running || ''
  const [meta, setMeta] = useState<Record<string, GgufInfo>>({})
  const [history, setHistory] = useState<Brief[]>([])
  const [preset, setPreset] = useState<Settings>()
  const [record, set] = useState<Search>()
  const [err, fail] = useState('')
  const [busy, wait] = useState(false)
  const [loadError, loadFail] = useState('')
  const [errors, metaFail] = useState<string[]>([])
  const [revision, bump] = useState(0)
  const modelPaths = JSON.stringify(data.models)
  // Keep following the same result when the active job finishes.
  useEffect(() => {
    if (running && !id?.startsWith('T-')) go(running)
  }, [running, id])
  useEffect(() => {
    let live = true
    const warnings: string[] = []
    Promise.all(
      data.models.map(async (m) => {
        try {
          const info = await api<GgufInfo>('models/inspect?path=' + encodeURIComponent(m.path))
          return [m.path, info] as const
        } catch (e) {
          warnings.push(file(m.path) + ' · ' + (e as Error).message)
          return null
        }
      }),
    ).then((entries) => {
      if (live) {
        setMeta(Object.fromEntries(entries.filter((x) => x !== null)))
        metaFail(warnings)
      }
    })
    return () => {
      live = false
    }
  }, [modelPaths])
  useEffect(() => {
    let live = true
    let timer: number
    fail('')
    async function poll() {
      try {
        const detail = key ? await api<Search>('tuning/' + encodeURIComponent(key)) : undefined
        if (!live) return
        set(detail)
        loadFail('')
        if (detail?.status === 'running') timer = window.setTimeout(poll, 1200)
        else {
          const items = await api<Brief[]>('tuning')
          if (live) {
            setHistory(items)
            if (detail) refresh()
          }
        }
      } catch (e) {
        if (live) {
          loadFail((e as Error).message)
          timer = window.setTimeout(poll, 5000)
        }
      }
    }
    poll()
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [key, revision])
  async function launch(settings: Settings) {
    wait(true)
    fail('')
    try {
      const res = await api<{ id: string }>('tuning', settings)
      go(res.id)
      refresh()
    } catch (e) {
      fail((e as Error).message)
    } finally {
      wait(false)
    }
  }
  async function stop() {
    wait(true)
    fail('')
    try {
      await api('tuning/' + key + '/cancel', {})
      bump((n) => n + 1)
    } catch (e) {
      fail((e as Error).message)
    } finally {
      wait(false)
    }
  }
  function configure(s?: Settings) {
    setPreset(s)
    go('new')
  }
  const source = data.history.find((e) => e.id === id)
  const path = source && meta[source.model] ? source.model : data.models.find((m) => meta[m.path])?.path
  const initial = path && caps ? defaults(props, path, meta[path].n_layers || 0) : undefined
  const present = record?.id === key ? record : null
  const canReuse = !!preset?.models.every((p) => data.models.some((m) => m.path === p))
  return (
    <div className="optimizer">
      <div className="row space wrap opt-nav">
        <div className="row wrap">
          {key && present?.status !== 'running' ? (
            <button className="link" onClick={() => configure()}>
              <ArrowLeft size={16} />
              新建调优
            </button>
          ) : (
            <b>先初筛，再交替复测</b>
          )}
          {!key && preset && (
            <button className="link" onClick={() => setPreset(undefined)}>
              恢复默认
            </button>
          )}
        </div>
        {history.length > 0 && (
          <select
            className="model-select"
            aria-label="调优历史"
            value={key}
            onChange={(e) => go(e.target.value)}
          >
            <option value="" disabled>
              调优历史 · {history.length} 次
            </option>
            {history.map((s) => (
              <option key={s.id} value={s.id}>
                {date(s.started)} · {statuses[s.status]} · {s.done} 次
              </option>
            ))}
          </select>
        )}
      </div>
      {(err || loadError) && <div className="error">{err || loadError}</div>}
      {running && running !== key && (
        <button className="banner" onClick={() => go(running)}>
          查看正在运行的调优
        </button>
      )}
      {key ? (
        present ? (
          <TuneResults
            key={key}
            record={present}
            cancel={stop}
            reuse={configure}
            again={launch}
            waiting={busy || (present.status !== 'running' && (blocked || !!running))}
          />
        ) : (
          <div className="card empty">正在读取本机调优记录…</div>
        )
      ) : (
        <>
          {errors.map((msg) => (
            <p key={msg} className="error">
              {msg}
            </p>
          ))}
          {!data.models.length ? (
            <div className="card empty">
              请先在{' '}
              <a href="#models" className="link">
                模型库
              </a>{' '}
              中添加 GGUF 文件。
            </div>
          ) : !initial ? (
            <div className="card empty">
              {!caps
                ? '正在检查推理后端…'
                : errors.length
                  ? '没有可用的 GGUF 元数据'
                  : '正在读取模型元数据…'}
            </div>
          ) : (
            <>
              {source && path !== source.model && (
                <div className="error">所选实验的模型已不可用，请重新选择基准模型。</div>
              )}
              {preset && !canReuse && <div className="error">历史模型已移走，已恢复当前默认配置。</div>}
              <Setup
                props={props}
                meta={meta}
                key={JSON.stringify([preset, canReuse, path])}
                initial={canReuse ? preset! : initial}
                launch={launch}
                waiting={busy}
              />
            </>
          )}
        </>
      )}
    </div>
  )
}
