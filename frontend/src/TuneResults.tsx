import { useEffect, useRef, useState } from 'react'
import { init, use } from 'echarts/core'
import { BarChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import { Copy, Download, FileCode2, FileText, Play, Square, Terminal, Trophy } from 'lucide-react'
import { date, modelName } from './api'
import { PublishButton } from './Leaderboard'
import { MetricHelp } from './MetricDocs'
import {
  caches,
  fmt,
  objectives,
  statuses,
  strategies,
  type Candidate,
  type Search,
  type Settings,
} from './tuning'

use([BarChart, LineChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, SVGRenderer])

function download(record: Search) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(record, null, 2)], { type: 'application/json' }))
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = record.id + '.json'
  anchor.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function configuration(record: Search, row: Candidate) {
  const c = row.config
  return [
    record.models[c.model]?.quant_type || modelName(c.model),
    c.threads + ' 线程',
    c.gpu_layers ? 'GPU ' + c.gpu_layers + ' 层' : 'CPU',
    '批 ' + c.batch,
    'KV ' + caches[c.kv_cache],
  ].join(' · ')
}

function serverFlags(row: Candidate, ubatch?: number | null) {
  const c = row.config
  const parts = [
    `-t ${c.threads}`,
    `-ngl ${c.gpu_layers}`,
    `-b ${c.batch}`,
    ...(ubatch != null ? [`-ub ${ubatch}`] : []),
    `-ctk ${c.kv_cache}`,
    `-ctv ${c.kv_cache}`,
  ]
  if (c.kv_cache !== 'f16') parts.push('-fa on')
  return parts.join(' ')
}

function TuneChart({ record, unit }: { record: Search; unit: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const candidates = record.candidates
  const completedCount = candidates.filter((c) => c.screen || c.validation).length

  useEffect(() => {
    if (!ref.current || completedCount === 0) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    const labels = candidates.map((c) => c.id)
    const screenScores = candidates.map((c) =>
      c.screen ? Number(c.screen.score.toFixed(2)) : null,
    )
    const valScores = candidates.map((c) =>
      c.validation?.eligible ? Number(c.validation.score.toFixed(2)) : null,
    )
    const predictedScores = candidates.map((c) =>
      c.surrogate?.predicted != null ? Number(c.surrogate.predicted.toFixed(2)) : null,
    )
    const hasPred = predictedScores.some((v) => v != null)

    let bestSoFar = 0
    const envelope = candidates.map((c) => {
      const s = c.screen?.eligible ? c.screen.score : 0
      if (s > bestSoFar) bestSoFar = s
      return c.screen ? Number(bestSoFar.toFixed(2)) : null
    })

    chart.setOption({
      animationDuration: 300,
      grid: { left: 48, right: 20, top: 34, bottom: 32 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'axis',
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 10,
        textStyle: { color: '#fff', fontSize: 12 },
        valueFormatter: (v: number) => (v == null ? '—' : `${v} ${unit}`),
      },
      legend: {
        top: 0,
        right: 8,
        textStyle: { color: '#5b6b82', fontSize: 11 },
      },
      xAxis: {
        type: 'category',
        data: labels,
        axisLabel: { color: '#68768c', fontSize: 11 },
        axisLine: { show: false },
        axisTick: { show: false },
      },
      yAxis: {
        type: 'value',
        min: 0,
        axisLabel: { color: '#79879b', fontSize: 11 },
        splitLine: { lineStyle: { color: '#e4e9f0', type: 'dashed' } },
      },
      series: [
        {
          name: '初筛得分',
          type: 'bar',
          barMaxWidth: 26,
          itemStyle: {
            borderRadius: [6, 6, 0, 0],
            color: (params: any) => {
              const row = candidates[params.dataIndex]
              if (row?.id === record.result?.winner) return '#00a58c'
              if (row?.screen && !row.screen.eligible) return '#e2a3a0'
              return '#c5c9f8'
            },
          },
          data: screenScores,
        },
        {
          name: '寻优最优包络',
          type: 'line',
          step: 'end',
          symbol: 'none',
          itemStyle: { color: '#514bdd' },
          lineStyle: { color: '#514bdd', width: 2.2 },
          data: envelope,
        },
        {
          name: '复测中位数',
          type: 'scatter',
          symbolSize: 12,
          itemStyle: { color: '#047864', borderColor: '#fff', borderWidth: 2 },
          data: valScores,
        },
        ...(hasPred
          ? [
              {
                name: 'GP 代理预测',
                type: 'line',
                symbol: 'diamond',
                symbolSize: 7,
                lineStyle: { color: '#d97706', width: 1.6, type: 'dashed' },
                itemStyle: { color: '#d97706' },
                data: predictedScores,
              },
            ]
          : []),
      ],
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [record.id, record.done, record.status, completedCount, unit])

  if (completedCount === 0) return null
  return <div className="chart" role="img" aria-label="自动调优寻优轨迹图" ref={ref} />
}

export function TuneResults({
  record,
  cancel,
  again,
  reuse,
  waiting,
}: {
  record: Search
  cancel: () => void
  again: (s: Settings) => void
  reuse: (s: Settings) => void
  waiting: boolean
}) {
  const [selection, select] = useState('')
  const [message, setMessage] = useState('')
  const [flagsMsg, setFlagsMsg] = useState('')
  const { status, result, candidates, settings } = record
  const live = status === 'running' || status === 'cancelling'
  const leader = candidates.find((c) => c.id === result?.winner)
  const focus =
    candidates.find((c) => c.id === selection) ||
    leader ||
    candidates.find((c) => c.id === record.current) ||
    candidates[0]
  const objective = settings.objective
  const strategy = settings.strategy || 'screen'
  const unit = objective === 'balanced' ? '组/s' : 't/s'
  const metric = leader?.validation
  const cmd = focus.samples[0]?.argv.map((a) => "'" + a.replaceAll("'", "''") + "'").join(' ')
  const command = cmd ? '& ' + cmd : ''
  const replayCmd = `.\\inferlab.cmd replay ${record.id}`
  const winnerFlags = leader ? serverFlags(leader, settings.ubatch) : ''
  const best = Math.max(0, ...candidates.map((c) => (c.validation?.eligible ? c.validation.score : 0)))
  const ranked = [...candidates].sort(
    (a, b) =>
      (b.validation?.eligible ? b.validation.score : 0) - (a.validation?.eligible ? a.validation.score : 0),
  )
  const baseUrl = '/api/tuning/' + encodeURIComponent(record.id)

  async function copyText(text: string, setter: (s: string) => void) {
    try {
      await navigator.clipboard.writeText(text)
      setter('已复制')
      window.setTimeout(() => setter(''), 2000)
    } catch {
      setter('请手动复制')
    }
  }

  function confirm() {
    const c = focus.config
    again({
      ...settings,
      models: [c.model],
      threads: [c.threads],
      batches: [c.batch],
      gpu_layers: [c.gpu_layers],
      caches: [c.kv_cache],
      strategy: 'screen',
      budget: 1,
    })
  }
  return (
    <>
      <div className="card pad tune-status">
        <div className="row space wrap">
          <div className="row wrap">
            <h2>
              {objectives[objective]} · {date(record.started)}
            </h2>
            <span className={'tag ' + status}>{statuses[status] || status}</span>
            <span className="tag">
              {strategies[strategy] || strategy}
              {record.surrogate_engine ? ` · ${record.surrogate_engine}` : ''}
            </span>
          </div>
          {live ? (
            <button disabled={waiting || status === 'cancelling'} onClick={cancel}>
              <Square size={14} />
              {status === 'cancelling' ? '正在取消…' : '取消调优'}
            </button>
          ) : (
            <div className="row wrap">
              {status === 'completed' && leader && <PublishButton sourceId={record.id} />}
              <a className="btn" download href={baseUrl + '/report?format=html'}>
                <Download size={15} />
                HTML 报告
              </a>
              <a className="btn" download href={baseUrl + '/report?format=md'}>
                <FileText size={15} />
                Markdown
              </a>
              <a className="btn" download href={baseUrl + '/trials.csv'}>
                <Download size={15} />
                CSV
              </a>
              <a
                className="btn"
                download
                href={baseUrl + '/suite'}
                title="导出声明式 suite.json，可用 inferlab.cmd suite 一键复跑"
              >
                <FileCode2 size={15} />
                复现套件
              </a>
              <button onClick={() => download(record)} title="含本地路径和原始命令">
                JSON
              </button>
              <button onClick={() => reuse(settings)}>复用设置</button>
            </div>
          )}
        </div>
        <p>
          组合空间 {record.space} 组 · 初筛 {candidates.length} 组 · 入围组各复测 {settings.repeats} 次（ABBA 交替）·{' '}
          {record.done} 次测量已结束
        </p>
        <p>
          {settings.models.map(modelName).join('、')} · C01 为基线 · 输入 {settings.prompt ?? 512}、生成{' '}
          {settings.generation ?? 128} tokens
          {settings.depth ? ' · 预填上下文 ' + settings.depth + ' tokens' : ''}
          {settings.ubatch != null ? ' · 微批 ' + settings.ubatch : ''}
        </p>
        <p>
          进程内存上限 {settings.max_rss_mib ? settings.max_rss_mib + ' MiB' : '不限'} · 最低输入{' '}
          {settings.min_prefill ? settings.min_prefill + ' t/s' : '不限'} · 最低生成{' '}
          {settings.min_decode ? settings.min_decode + ' t/s' : '不限'}
        </p>
        {live && (
          <>
            <progress value={record.done} max={record.total} />
            <div className="row space">
              <b>
                {record.stage === 'screen' ? '正在初筛' : '正在独立复测 · 第 ' + record.repeat + ' 轮'}{' '}
                {record.current}
              </b>
              <span>
                {record.done} / {record.total} 次
              </span>
            </div>
          </>
        )}
        {record.error && <div className="error">{record.error}</div>}
        {status === 'cancelled' && <p>已停止。保留已测样本，不生成推荐。</p>}
      </div>
      {leader && metric && result && (
        <section className="card tune-winner">
          <div className="row wrap">
            <Trophy size={19} />
            <b>
              {candidates.length === 1 ? '单组复测' : '复测中位数最高'} · {leader.id}
            </b>
            {candidates.length > 1 && result.gain_pct != null && (
              <span className="tag completed">
                比基线 {result.gain_pct >= 0 ? '+' : ''}
                {result.gain_pct.toFixed(1)}%
              </span>
            )}
          </div>
          <h3>{configuration(record, leader)}</h3>
          <div className="winner-grid">
            <div>
              <small>输入处理 · t/s</small>
              <strong>{fmt(metric.prefill)}</strong>
            </div>
            <div>
              <small>文本生成 · t/s</small>
              <strong>{fmt(metric.decode)}</strong>
            </div>
            <div>
              <small>峰值内存 · MiB</small>
              <strong>{fmt(metric.peak_mib)}</strong>
            </div>
            <div>
              <small>复测范围 · {unit}</small>
              <strong>
                {fmt(metric.low)} – {fmt(metric.high)}
              </strong>
            </div>
          </div>
          <div className="winner-flags row space wrap">
            <div className="row wrap">
              <Terminal size={15} />
              <code>{winnerFlags}</code>
            </div>
            <div className="row wrap">
              <button className="ghost-light" onClick={() => copyText(winnerFlags, setFlagsMsg)}>
                <Copy size={14} />
                {flagsMsg || '复制推理参数'}
              </button>
              <button className="ghost-light" onClick={() => copyText(replayCmd, setFlagsMsg)}>
                <Terminal size={14} />
                复制 CLI 复跑命令
              </button>
            </div>
          </div>
          {result.gain_pct == null && <p>基线未通过约束筛选。</p>}
          {result.overlaps.length > 0 && (
            <p className="warn">
              与 {result.overlaps.join('、')} 复测区间接近，可增加复测轮次进一步区分。
            </p>
          )}
        </section>
      )}

      {candidates.some((c) => c.screen || c.validation) && (
        <section className="card pad section-gap">
          <div className="row space wrap">
            <h2 className="row">
              寻优轨迹与候选表现
              <MetricHelp id="bayesian_gp" />
            </h2>
            <small>
              目标：{objectives[objective]} ({unit})
            </small>
          </div>
          <TuneChart record={record} unit={unit} />
        </section>
      )}

      <div className="row space section-title">
        <h2>配置对比</h2>
        <small>
          按{objectives[objective]}排序 · {unit}
        </small>
      </div>
      <div className="card scroll tune-table">
        <table>
          <thead>
            <tr>
              {[
                '配置',
                '权重',
                '线程',
                'GPU 层',
                '批大小',
                'KV',
                ...(strategy === 'bayesian' ? ['GP 预测'] : []),
                '初筛',
                '复测中位数',
                '状态',
              ].map((title) => (
                <th key={title}>{title}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ranked.map((r) => {
              const s = r.validation ?? r.screen
              const label =
                s && !s.eligible
                  ? s.reason
                  : r.validation
                    ? '复测通过'
                    : live && record.current === r.id
                      ? '测量中'
                      : r.screen
                        ? '仅初筛'
                        : '未完成'
              return (
                <tr
                  key={r.id}
                  className={'clickable ' + (r.id === focus.id ? 'chosen' : '')}
                  onClick={() => {
                    select(r.id)
                    setMessage('')
                  }}
                >
                  <td>
                    <button className="link">
                      {r.id}
                      {r.id === leader?.id && <Trophy size={14} />}
                    </button>
                  </td>
                  <td title={r.config.model}>{record.models[r.config.model]?.quant_type || 'GGUF'}</td>
                  <td>{r.config.threads}</td>
                  <td>{r.config.gpu_layers}</td>
                  <td>{r.config.batch}</td>
                  <td>{caches[r.config.kv_cache]}</td>
                  {strategy === 'bayesian' && (
                    <td>
                      {r.surrogate?.predicted != null
                        ? `${r.surrogate.predicted.toFixed(1)} ± ${(r.surrogate.std ?? 0).toFixed(1)}`
                        : '种子'}
                    </td>
                  )}
                  <td>{fmt(r.screen?.score)}</td>
                  <td>
                    <b>{fmt(r.validation?.score)}</b>
                    {!!best && r.validation?.eligible && (
                      <div
                        className="tune-meter"
                        style={{ width: (r.validation.score / best) * 100 + '%' }}
                      />
                    )}
                  </td>
                  <td>
                    <span
                      className={'tag ' + (s && !s.eligible ? 'failed' : r.validation ? 'completed' : '')}
                      title={label || ''}
                    >
                      {label?.slice(0, 15)}
                    </span>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <div className="card pad tune-samples">
        <div className="row space wrap">
          <h2>{focus.id} · 逐次实测</h2>
          {!live && (
            <button onClick={confirm} disabled={waiting}>
              <Play size={14} />
              单独复测此配置
            </button>
          )}
        </div>
        <p>{configuration(record, focus)}</p>
        <p>{focus.config.model}</p>
        {(focus.validation?.reason || focus.screen?.reason) && (
          <div className="error">{focus.validation?.reason || focus.screen?.reason}</div>
        )}
        <div className="scroll">
          <table className="mini-table">
            <thead>
              <tr>
                <th>样本</th>
                <th>阶段</th>
                <th>输入 t/s</th>
                <th>生成 t/s</th>
                <th>内存 MiB</th>
                <th>状态</th>
              </tr>
            </thead>
            <tbody>
              {focus.samples.map((s) => (
                <tr key={s.id}>
                  <td>{s.id}</td>
                  <td>{s.stage === 'screen' ? '初筛' : '复测'}</td>
                  <td>{fmt(s.prefill)}</td>
                  <td>{fmt(s.decode)}</td>
                  <td>{fmt(s.peak_mib)}</td>
                  <td>{statuses[s.status]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {command && (
          <>
            <div className="row space">
              <b>PowerShell 复现命令</b>
              <button className="link" onClick={() => copyText(command, setMessage)}>
                <Copy size={15} />
                {message || '复制命令'}
              </button>
            </div>
            <code>{command}</code>
          </>
        )}
        <div className="row space">
          <b>CLI 复跑命令</b>
          <code>{replayCmd}</code>
        </div>
        <small>results/tuning/{record.id}</small>
      </div>
    </>
  )
}
