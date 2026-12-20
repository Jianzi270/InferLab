import { useEffect, useState } from 'react'
import { ChevronDown, ChevronRight, Download, RotateCcw, Square } from 'lucide-react'
import { active, api, date, file, states } from './api'
import {
  deviceName, fitUrl, memory, type FitConfig, type FitReport,
  type FitRow, type FitSummary, type Rates, type StartProps,
} from './fitTypes'
import { PublishButton } from './Leaderboard'
import { MetricHelp } from './MetricDocs'
import { caches } from './tuning'

function conditions(c: FitConfig) {
  const batch = c.batch ?? 512
  const kv = caches[c.kv_cache ?? 'f16'] || 'FP16'
  return deviceName(c.device) + ' · 输入 ' + c.prompt + ' / 生成 ' + c.generation +
    ' tokens · Batch ' + batch + (c.ubatch != null ? ' / 微批 ' + c.ubatch : '') +
    ' · KV ' + kv + ' · ' + c.threads + ' 线程 · 每项 ' + c.repeats + ' 次'
}

export function FitHistory({ running }: { running?: string | null }) {
  const [items, setItems] = useState<FitSummary[]>()
  const [error, setError] = useState('')
  useEffect(() => {
    let live = true
    api<FitSummary[]>('fit')
      .then((data) => { if (live) { setItems(data); setError('') } })
      .catch((e) => { if (live) setError(e.message) })
    return () => { live = false }
  }, [running])
  if (error) return <div className="error">{error}</div>
  if (!items?.length) return <div className="card empty">{items ? '没有实测记录，勾选本地模型后即可开始。' : '正在读取实测记录…'}</div>
  return (
    <section className="card fit-history">
      <h2>实测记录</h2>
      {items.map(({ id, started, config, status }) => (
        <a className="row clickable" href={'#' + fitUrl(id)} key={id}>
          <div>
            <b>{file(config.models[0])}{config.models.length > 1 && ' 等 ' + config.models.length + ' 个模型'}</b>
            <p>{date(started)} · {conditions(config)}</p>
          </div>
          <span className={'tag ' + status}>{states[status]}</span>
          <ChevronRight size={17} />
        </a>
      ))}
    </section>
  )
}

function Speed({ rates }: { rates: Rates | null }) {
  if (!rates) return <>—</>
  return (
    <div>
      <strong>{rates.median.toFixed(2)}</strong>
      <small>{rates.min.toFixed(2)}–{rates.max.toFixed(2)}</small>
    </div>
  )
}

function Measurement({ row, config, start, disabled }: StartProps & { row: FitRow; config: FitConfig }) {
  const [expanded, setExpanded] = useState(false)
  const { backend, actual_device, status, done, error, stage, verified, meets_target } = row
  const completed = status === 'completed'
  const label = completed
    ? verified ? '实测通过' : '仅独立测速'
    : status === 'skipped' ? '已跳过' : states[status]
  return (
    <tbody>
      <tr className="clickable" onClick={() => setExpanded(!expanded)}>
        <td className="fit-name">
          <button className="plain" title={row.path || row.name} aria-expanded={expanded}
            aria-label={row.name + ' ' + (row.quant || '') + ' 实测详情'}>{row.name}</button>
          <small>{row.quant || '未知量化'} · {actual_device ? deviceName(actual_device) : '设备未确认'}</small>
        </td>
        <td data-label="输入 / 生成"><div>{config.prompt} / {config.generation}<small>{verified ? '联合验证通过' : '该长度未验证'}</small></div></td>
        <td data-label="输入 (t/s)"><Speed rates={row.prefill} /></td>
        <td data-label="生成 (t/s)"><Speed rates={row.decode} /></td>
        <td data-label="内存 / 显存"><div>{memory(row.peak_mib)}<small>{memory(row.vram_peak_mib)}</small></div></td>
        <td data-label="实测结论">
          <div>
            <span className={'tag ' + (completed && !verified ? 'partial' : status)}>{label}</span>
            <small>{completed ? '已测 ' + done + ' 次' : stage}
              {meets_target != null && <b className={meets_target ? 'fit-ok' : 'fit-alert'}>{meets_target ? ' · 达标' : ' · 未达标'}</b>}
            </small>
          </div>
        </td>
        <td className="fit-more">{expanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}</td>
      </tr>
      {(expanded || error) && (
        <tr className="fit-expanded"><td colSpan={7}>
          {error && <b className="fit-alert">{stage} · {error}</b>}
          {expanded && (
            <>
              <div className="row space wrap">
                <p>完成 {done} / {config.repeats} 次 · 实际设备 {actual_device ? deviceName(actual_device) : '未知'}
                  {backend?.offloaded_layers != null && ' · 卸载 ' + backend.offloaded_layers + ' 层'}
                </p>
                {row.path && <button className="link" disabled={disabled} onClick={() => start({ ...config, models: [row.path!] })}>
                  <RotateCcw size={15} />单独复测
                </button>}
              </div>
              {backend && <p>llama.cpp {backend.build_number || '未知版本'} · {backend.build_commit} · 批大小 {backend.n_batch ?? '未知'} · K/V {backend.type_k} / {backend.type_v}</p>}
              <p>预估内存 {memory(row.estimate.ram_mib)} · 预估显存 {memory(row.estimate.vram_mib)} · {row.estimate.reason}</p>
              {row.vram_note && <p>{row.vram_note}</p>}
              <p>{row.path}</p>
              {row.sha256 && <p>SHA-256 · {row.sha256}</p>}
            </>
          )}
        </td></tr>
      )}
    </tbody>
  )
}

export function FitResults({ id, start, disabled }: StartProps & { id: string }) {
  const [report, setReport] = useState<FitReport>()
  const [error, setError] = useState('')
  const [stopping, setStopping] = useState(false)
  const [retry, setRetry] = useState(0)
  const url = fitUrl(id)
  useEffect(() => {
    let live = true
    let timer: number
    async function poll() {
      try {
        const data = await api<FitReport>(url)
        if (!live) return
        setReport(data)
        setError('')
        if (!active(data.status)) return
      } catch (e) {
        if (!live) return
        setError((e as Error).message)
        return
      }
      timer = window.setTimeout(poll, 1500)
    }
    poll()
    return () => { live = false; clearTimeout(timer) }
  }, [url, retry])
  async function cancel() {
    setStopping(true)
    try {
      await api(url + '/cancel', {})
    } catch (e) {
      setStopping(false)
      setError((e as Error).message)
    }
  }
  const failure = error && <div className="error row wrap">
    {error}<button className="link" onClick={() => setRetry(retry + 1)}>重新读取</button>
  </div>
  if (!report) return failure || <div className="card empty">正在读取测试进度…</div>
  const { rows, status, config, resources } = report
  const running = active(status)
  const current = rows.find((item) => item.status === 'running')
  const finished = rows.filter((item) => !active(item.status)).length
  const repeats = config.repeats
  const success = rows.filter((item) => item.status === 'completed').length
  return (
    <>
      <div className="card fit-plan">
        <div className="row space wrap">
          <div className="row">
            <h2 className="row">实测结果 <MetricHelp id="fit_and_leaderboard" /></h2>
            <span className={'tag ' + status}>{states[status]}</span>
            <small>{running ? finished + ' / ' + rows.length + ' 项' : success + ' / ' + rows.length + ' 项完成测速'}</small>
          </div>
          {running ?
            <button disabled={stopping} onClick={cancel}><Square size={15} />{stopping ? '取消中…' : '取消实测'}</button>
          : <div className="row wrap">
            {success > 0 && <PublishButton sourceId={report.id} />}
            <a className="btn" href={'/api/' + url + '/report.json'} download><Download size={16} />导出 JSON</a>
            <button className="primary" disabled={disabled} onClick={() => start(config)}>
              <RotateCcw size={16} />按原配置复测
            </button>
          </div>}
        </div>
        <p>{conditions(config)} · 单次超时 {config.timeout} 秒
          {config.min_decode != null && ' · 最低生成速度 ' + config.min_decode + ' t/s'}</p>
        <p>{date(report.started)} · {resources.cpu} · {resources.gpus.join(' / ') || '显卡未知'} · 机器 {report.machine_id}</p>
        {running && <>
          <progress value={finished * repeats + (current?.done || 0)} max={rows.length * repeats} />
          <p role="status">{current ? current.name + ' · ' + (current.quant || '') + ' · ' + current.stage + ' · 已测 ' + current.done + ' / ' + repeats + ' 次' : '准备测试…'}</p>
        </>}
      </div>
      {failure || (report.error && <div className="error">{report.error}</div>)}
      <div className="card table-card section-gap">
        <table className="fit-table fit-results">
          <thead><tr>
            <th>模型 / 设备</th><th>输入 / 生成</th><th>输入 (t/s)</th><th>生成 (t/s)</th>
            <th>内存 / 显存</th><th>实测结论</th><th />
          </tr></thead>
          {rows.map((row) => <Measurement key={row.path} row={row} config={config} start={start} disabled={running || disabled} />)}
        </table>
      </div>
    </>
  )
}
