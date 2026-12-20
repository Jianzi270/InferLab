import { useEffect, useState } from 'react'
import { ChevronDown, ChevronRight, CircuitBoard, Cpu, FolderPlus, Play, SlidersHorizontal } from 'lucide-react'
import { api, type Hardware, type State } from './api'
import { AddModel } from './Bench'
import { FitHistory, FitResults } from './FitResults'
import { MetricHelp } from './MetricDocs'
import { caches, type KV } from './tuning'
import { fitUrl, memory, type Candidate, type FitConfig, type Preview, type Resources, type StartProps, type Workload } from './fitTypes'
import './fit.css'

function Capacity({ label, free, total }: { label: string; free: number | null; total: number | null }) {
  return (
    <div>
      <small>{label}可用</small>
      <div><b>{memory(free)}</b> <small>/ {memory(total)}</small></div>
      {free != null && total != null && total > 0 && (
        <div className="fit-meter"><div style={{ width: Math.min(free / total, 1) * 100 + '%' }} /></div>
      )}
    </div>
  )
}

function Machine({ resources: r, device }: { resources: Resources; device: string }) {
  const gpu = r.devices.find((item) => item.id === device) ?? r.devices[0]
  const gpuNames = r.gpus.join(' · ') || gpu?.name
  return (
    <section className="card fit-machine">
      <div>
        <small className="row"><Cpu size={16} />处理器</small>
        <b title={r.cpu}>{r.cpu?.replace(/^\d+th Gen /, '').replace('Intel(R) Core(TM)', 'Intel Core') || '未知'}</b>
        <small>{r.logical_threads} 逻辑线程</small>
      </div>
      <div>
        <small className="row"><CircuitBoard size={16} />显卡</small>
        <b title={gpuNames}>{gpuNames?.replace('NVIDIA GeForce ', '').replace(' Laptop GPU', '') || '未知'}</b>
        <small title={r.devices.map((item) => item.id + ' · ' + item.name).join('\n')}>
          {r.devices.length ? '可用后端设备 · ' + r.devices.map((item) => item.id).join(' / ') : '后端未识别可用 GPU'}
        </small>
      </div>
      <Capacity label="内存" free={r.available_mib} total={r.total_mib} />
      <Capacity label={(r.devices.length > 1 && gpu ? gpu.id + ' ' : '') + '显存'} free={gpu?.free_mib ?? null} total={gpu?.total_mib ?? null} />
    </section>
  )
}

const estimateLabels = { likely: '可运行', tight: '资源不足', unknown: '待检测' }

function OptionRow({ model, checked, toggle, tokens }: {
  model: Candidate; checked: boolean; toggle: () => void; tokens: number
}) {
  const [open, expand] = useState(false)
  const { estimate: e, name, quant, path, error } = model
  const label = name + ' ' + (quant || '')
  const conclusion = error ? '文件异常' : model.context_limit != null && tokens > model.context_limit
    ? '上下文超限' : estimateLabels[e.status]
  return (
    <tbody>
      <tr className={'clickable' + (checked ? ' fit-selected' : '')} onClick={() => expand(!open)}>
        <td className="fit-check" onClick={(event) => event.stopPropagation()}>
          {path && <input type="checkbox" aria-label={'选择 ' + label} checked={checked} onChange={toggle} />}
        </td>
        <td className="fit-name">
          <button type="button" className="plain" aria-expanded={open} aria-label={label + ' 估算依据'} title={path || name}>{name}</button>
          <small>{path ? '本地文件' : '参考规格'}</small>
        </td>
        <td data-label="量化">{quant || '未知'}</td>
        <td data-label="预计内存">{memory(e.ram_mib)}</td>
        <td data-label="预计显存">{memory(e.vram_mib)}</td>
        <td data-label="估算结论">
          <span className={'tag ' + (error ? 'failed' : e.status)}>{conclusion}</span>
        </td>
        <td className="fit-more">{open ? <ChevronDown size={16} /> : <ChevronRight size={16} />}</td>
      </tr>
      {open && (
        <tr className="fit-expanded">
          <td colSpan={7}>
            <b>{error || e.reason}</b>
            <p>权重 {memory(e.weights_mib)} · 上下文缓存 {memory(e.kv_mib)} · 模型上下文上限 {model.context_limit == null ? '未知' : model.context_limit + ' tokens'}</p>
            {e.notes.map((note, index) => <p key={index}>{note}</p>)}
            {path && <p>{path}</p>}
          </td>
        </tr>
      )}
    </tbody>
  )
}

type FitProps = {
  id?: string
  data: State
  hardware?: Hardware
  blocked: boolean
  refresh: () => void
}

function Candidates({ data, hardware, refresh, start, disabled }: FitProps & StartProps) {
  const maxThreads = hardware?.logical_threads || 1
  const [config, setConfig] = useState<Workload>({
    device: 'cpu', prompt: 512, generation: 128, threads: Math.min(8, maxThreads),
    repeats: 3, timeout: 180, min_decode: null, batch: 512, ubatch: null, kv_cache: 'f16',
  })
  const [preview, setPreview] = useState<Preview>()
  const [selected, setSelected] = useState<string[]>()
  const [localOnly, setLocalOnly] = useState(false)
  const [adding, setAdding] = useState(false)
  const [advanced, setAdvanced] = useState(true)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const { device, prompt, generation, kv_cache } = config
  const modelsKey = JSON.stringify(data.models)
  const validLengths = Number.isInteger(prompt) && prompt >= 1 && prompt <= 131072 &&
    Number.isInteger(generation) && generation >= 1 && generation <= 32768
  useEffect(() => {
    if (!validLengths) return
    let live = true
    setLoading(true)
    setError('')
    const timer = setTimeout(async () => {
      try {
        const next = await api<Preview>('fit/preview', { device, prompt, generation, kv_cache })
        if (!live) return
        setPreview(next)
        const local = next.candidates.filter((item) => item.path)
        setSelected((previous) => previous
          ? previous.filter((path) => local.some((item) => item.path === path))
          : local.filter((item) => item.estimate.status === 'likely' && !item.error).slice(0, 2).map((item) => item.path!))
      } catch (e) {
        if (live) setError((e as Error).message)
      } finally {
        if (live) setLoading(false)
      }
    }, 300)
    return () => { live = false; clearTimeout(timer) }
  }, [device, prompt, generation, kv_cache, validLengths, hardware, modelsKey])

  function numberField(key: Exclude<keyof Workload, 'device' | 'kv_cache'>, label: string, max?: number) {
    const optional = key === 'min_decode' || key === 'ubatch'
    const isFloat = key === 'min_decode'
    const placeholder = key === 'ubatch'
      ? '自动 · ' + Math.min(config.batch || 512, 512)
      : optional ? '不限' : undefined
    return (
      <label>{label}
        <input
          type="number" required={!optional} min={isFloat ? 0 : 1} max={max} step={isFloat ? 'any' : 1}
          value={optional ? config[key] ?? '' : config[key] || ''} placeholder={placeholder}
          onChange={(event) => setConfig({ ...config, [key]: optional && !event.target.value ? null : Number(event.target.value) })}
        />
      </label>
    )
  }
  const models = selected || []
  const rows = preview?.candidates || []
  const visible = localOnly ? rows.filter((row) => row.path) : rows
  const chosen = rows.filter((row) => row.path && models.includes(row.path))
  const resources = preview?.resources
  const missingDevice = device !== 'cpu' && !resources?.devices.some((gpu) => gpu.id === device)
  const invalidBatch = !Number.isInteger(config.batch) || config.batch < 1 || config.batch > 8192 ||
    (config.ubatch !== null && (!Number.isInteger(config.ubatch) || config.ubatch < 1 || config.ubatch > config.batch))
  const invalidAdvanced = !Number.isInteger(config.threads) || config.threads < 1 || config.threads > maxThreads ||
    !Number.isInteger(config.timeout) || config.timeout < 1 || config.timeout > 3600
  const invalid = invalidBatch || invalidAdvanced || !validLengths || config.min_decode === 0 || !!error || !resources?.bench_path ||
    !chosen.length || models.length > 32 || missingDevice
  return (
    <>
      {resources && <Machine resources={resources} device={device} />}
      <form id="fit-config" className="card fit-config" onSubmit={(event) => {
        event.preventDefault()
        if (!disabled && !loading && !invalid) start({ ...config, models })
      }}>
        <div className="row space wrap">
          <h2>测试条件</h2>
          <button type="button" className="link" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}>
            <SlidersHorizontal size={15} />
            {advanced
              ? '收起更多参数'
              : 'Batch ' + config.batch + ' · KV ' + caches[config.kv_cache] + ' · ' + config.threads + ' 线程 · 超时 ' + config.timeout + ' 秒'}
          </button>
        </div>
        <div className="fit-fields">
          <label>推理设备
            <select value={device} onChange={(event) => setConfig({ ...config, device: event.target.value })}>
              <option value="cpu">CPU</option>
              {missingDevice && <option disabled value={device}>{device} · 不可用</option>}
              {resources?.devices.map((gpu) => <option value={gpu.id} key={gpu.id}>{gpu.id} · {gpu.name}</option>)}
            </select>
          </label>
          {numberField('prompt', '输入 tokens', 131072)}
          {numberField('generation', '生成 tokens', 32768)}
          {numberField('repeats', '重复次数', 20)}
          {numberField('min_decode', '最低生成速度 (t/s)')}
          {advanced && numberField('batch', 'Batch 大小', 8192)}
          {advanced && numberField('ubatch', '微批大小', config.batch || 8192)}
          {advanced && (
            <label>KV 缓存精度
              <select value={kv_cache} onChange={(event) => setConfig({ ...config, kv_cache: event.target.value as KV })}>
                {Object.entries(caches).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
              </select>
            </label>
          )}
          {advanced && numberField('threads', 'CPU 线程数', maxThreads)}
          {advanced && numberField('timeout', '单次超时 (秒)', 3600)}
        </div>
        {!validLengths && <p role="alert">输入长度可设为 1–131072，生成长度可设为 1–32768。</p>}
        {invalidBatch && <p role="alert">Batch 大小应为 1–8192 的整数，微批大小须为不超过 Batch 的正整数或留空。</p>}
        {invalidAdvanced && <p role="alert">请将线程数设为 1–{maxThreads}，单次超时设为 1–3600 秒。</p>}
        {config.min_decode === 0 && <p role="alert">最低生成速度应大于 0，也可以留空。</p>}
      </form>
      {error && <div className="error" role="alert">{error}。请刷新数据重试。</div>}
      {resources && !resources.bench_path && <div className="error">未找到 llama-bench。仍可查看估算，实测前请配置 INFERLAB_BENCH。</div>}
      <div className="section-title row space wrap">
        <div className="row">
          <h2 className="row">候选模型 <MetricHelp id="fit_and_leaderboard" /></h2>
          <div className="switch">
            <button className={localOnly ? '' : 'on'} aria-pressed={!localOnly} onClick={() => setLocalOnly(false)}>全部 {rows.length}</button>
            <button className={localOnly ? 'on' : ''} aria-pressed={localOnly} onClick={() => setLocalOnly(true)}>本地 {rows.filter((item) => item.path).length}</button>
          </div>
        </div>
        <div className="row">
          <button aria-expanded={adding} onClick={() => setAdding(!adding)}><FolderPlus size={16} />添加模型</button>
          <button type="submit" form="fit-config" className="primary" disabled={disabled || loading || invalid}>
            <Play size={15} fill="currentColor" />开始实测{models.length ? ' · ' + models.length : ''}
          </button>
        </div>
      </div>
      {adding && <div className="card fit-add">
        <AddModel select={(path) => {
          if (!models.includes(path)) setSelected([...models, path])
          setAdding(false)
          refresh()
        }} />
      </div>}
      {models.length > 32 && <div className="error">每批最多选择 32 个本地文件。</div>}
      {chosen.some((item) => item.estimate.status === 'tight') && <p className="fit-alert">预检时资源紧张或超出上下文上限的模型将跳过。</p>}
      {chosen.some((item) => item.estimate.status === 'unknown' && !item.error) && <p className="fit-alert">部分模型的资源需求未知，实测时将尝试加载。</p>}
      <div className="card table-card">
        {(!validLengths || loading) && (
          <div className="fit-hint" role="status">
            {!validLengths ? '请先修正输入和生成长度。' : '正在更新资源估算…'}
          </div>
        )}
        {!error && validLengths && visible.length > 0 && (
          <table className="fit-table fit-options" aria-busy={loading}>
            <thead><tr><th /><th>模型</th><th>量化</th><th>预计内存</th><th>预计显存</th><th>估算结论</th><th /></tr></thead>
            {visible.map((item) => (
              <OptionRow key={item.path || item.name + item.quant} model={item} tokens={prompt + generation}
                checked={!!item.path && models.includes(item.path)}
                toggle={() => setSelected(models.includes(item.path!) ? models.filter((m) => m !== item.path) : [...models, item.path!])} />
            ))}
          </table>
        )}
        {!loading && !error && !visible.length && <div className="empty">暂无候选模型，请添加本地 GGUF 文件。</div>}
      </div>
    </>
  )
}

export function Fit(props: FitProps) {
  const [sending, setSending] = useState(false)
  const [error, setError] = useState('')
  async function start(config: FitConfig) {
    setSending(true)
    setError('')
    try {
      const result = await api<{ id: string }>('fit', config)
      props.refresh()
      location.hash = fitUrl(result.id)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setSending(false)
    }
  }
  const action = { start, disabled: props.blocked || sending }
  if (props.id === 'history') return <FitHistory running={props.data.fitting} />
  return (
    <>
      {error && <div className="error" role="alert">{error}</div>}
      {props.id
        ? <FitResults id={props.id} {...action} />
        : <Candidates {...props} {...action} />}
    </>
  )
}
