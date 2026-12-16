import { useEffect, useMemo, useRef, useState } from 'react'
import { init, use } from 'echarts/core'
import { BarChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import {
  Check,
  Coins,
  Cpu,
  Download,
  CircuitBoard,
  Layers,
  Scale,
  Share2,
  Trash2,
  Upload,
} from 'lucide-react'
import {
  api,
  date,
  modelName,
  type Experiment,
  type LeaderboardEntry,
  type LeaderboardPayload,
  type QuantMeta,
} from './api'
import type { FitSummary } from './fitTypes'
import type { Brief as TuneBrief } from './tuning'
import './leaderboard.css'

use([BarChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, SVGRenderer])

type ViewTab = 'cpu' | 'gpu' | 'quant' | 'framework' | 'value'
type SourceFilter = 'all' | 'user' | 'local'
type MetricKey = 'decode_tps' | 'prefill_tps'

const TABS: { key: ViewTab; label: string; icon: typeof Cpu }[] = [
  { key: 'cpu', label: 'CPU 排行', icon: Cpu },
  { key: 'gpu', label: 'GPU 排行', icon: CircuitBoard },
  { key: 'quant', label: '量化速度与精度', icon: Scale },
  { key: 'framework', label: '框架 / 后端对比', icon: Layers },
  { key: 'value', label: '硬件性价比', icon: Coins },
]

const SOURCE_LABELS: Record<LeaderboardEntry['source'], string> = {
  local: '本机实测',
  imported: '社区导入',
  reference: '参考基准',
}

export function PublishButton({ sourceId }: { sourceId: string }) {
  const [state, setState] = useState<'idle' | 'busy' | 'done' | 'err'>('idle')
  const [msg, setMsg] = useState('')
  async function run() {
    setState('busy')
    setMsg('')
    try {
      const res = await api<{ added: number; updated: number }>('leaderboard/publish', { source_id: sourceId })
      setState('done')
      setMsg(`已发布 ${res.added + res.updated} 条`)
    } catch (e) {
      setState('err')
      setMsg((e as Error).message)
    }
  }
  if (state === 'done') {
    return (
      <a className="btn" href="#leaderboard" title={msg}>
        <Check size={15} />
        已入榜 · 查看排行
      </a>
    )
  }
  return (
    <button onClick={run} disabled={state === 'busy'} title={msg || '脱敏发布到排行榜'}>
      <Share2 size={15} />
      {state === 'busy' ? '发布中…' : state === 'err' ? '重试发布' : '发布到排行榜'}
    </button>
  )
}

const PRICE_STORAGE_KEY = 'inferlab_custom_prices_v1'

function shortDevice(name: string) {
  return name
    .replace(/^\d+th Gen /, '')
    .replace('Intel(R) Core(TM) ', 'Intel Core ')
    .replace('NVIDIA GeForce ', '')
    .replace('AMD Radeon ', '')
    .replace(' Laptop GPU', ' Laptop')
}

function shortModel(name: string) {
  return name.replace(/-Instruct$/i, '').replace(/^Qwen2\.5-/i, 'Q2.5-')
}

function loadSavedPrices(): Record<string, number> {
  try {
    const raw = localStorage.getItem(PRICE_STORAGE_KEY)
    const parsed = raw ? JSON.parse(raw) : {}
    return parsed && typeof parsed === 'object' ? parsed : {}
  } catch {
    return {}
  }
}

function RankingBarChart({
  rows,
  metric,
  unit,
  labelFn,
  valueFn,
}: {
  rows: LeaderboardEntry[]
  metric: string
  unit: string
  labelFn: (r: LeaderboardEntry) => string
  valueFn: (r: LeaderboardEntry) => number
}) {
  const ref = useRef<HTMLDivElement>(null)
  const top = rows.slice(0, 12)
  useEffect(() => {
    if (!ref.current || !top.length) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    const ordered = [...top].reverse()
    chart.setOption({
      animationDuration: 300,
      grid: { left: 235, right: 64, top: 18, bottom: 28 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 10,
        textStyle: { color: '#fff', fontSize: 12 },
        formatter: (params: any) => {
          const idx = params[0]?.dataIndex
          const row = ordered[idx]
          if (!row) return ''
          const v = valueFn(row)
          return [
            `<b>${row.hardware.device_name}</b>`,
            `${row.model.name} · ${row.model.quant} · ${row.backend.framework} (${row.backend.backend_name})`,
            `${metric}：<b>${v.toFixed(2)} ${unit}</b>`,
            row.metrics.prefill_tps != null ? `Prefill：${row.metrics.prefill_tps.toFixed(1)} t/s` : '',
            `Decode：${row.metrics.decode_tps.toFixed(2)} t/s`,
            `来源：${SOURCE_LABELS[row.source]}`,
          ]
            .filter(Boolean)
            .join('<br/>')
        },
      },
      xAxis: {
        type: 'value',
        axisLabel: { color: '#68768c', fontSize: 11 },
        splitLine: { lineStyle: { color: '#e6ecf4', type: 'dashed' } },
      },
      yAxis: {
        type: 'category',
        data: ordered.map(labelFn),
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#1e2c43', fontSize: 12, width: 220, overflow: 'truncate' },
      },
      series: [
        {
          name: metric,
          type: 'bar',
          barMaxWidth: 24,
          label: {
            show: true,
            position: 'right',
            color: '#344663',
            fontSize: 11,
            fontWeight: 600,
            formatter: (p: any) => Number(p.value).toFixed(1),
          },
          data: ordered.map((r) => ({
            value: Number(valueFn(r).toFixed(2)),
            itemStyle: {
              borderRadius: [0, 6, 6, 0],
              color:
                r.source === 'local' ? '#00a58c' : r.source === 'imported' ? '#d97706' : '#514bdd',
            },
          })),
        },
      ],
    })
    const obs = new ResizeObserver(() => chart.resize())
    obs.observe(ref.current)
    return () => {
      obs.disconnect()
      chart.dispose()
    }
  }, [rows, metric, unit])

  if (!top.length) return null
  return <div className="lb-chart-tall" role="img" aria-label={metric + '排行图'} ref={ref} />
}

function QuantScatterChart({
  rows,
  quantMeta,
}: {
  rows: LeaderboardEntry[]
  quantMeta: Record<string, QuantMeta>
}) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!ref.current || !rows.length) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    // Keep the fastest backend per (device, quant) for a clean Pareto frontier chart
    const bestByQuant = new Map<string, LeaderboardEntry>()
    for (const r of rows) {
      const k = `${r.hardware.device_name}|${r.model.quant}`
      const prev = bestByQuant.get(k)
      if (!prev || r.metrics.decode_tps > prev.metrics.decode_tps) {
        bestByQuant.set(k, r)
      }
    }
    const points = [...bestByQuant.values()]
      .map((r) => {
        const meta = quantMeta[r.model.quant]
        const qScore = meta?.quality_score ?? (r.model.bits_per_weight ? Math.min(100, 60 + r.model.bits_per_weight * 5.2) : 92)
        return { row: r, qScore, meta }
      })
      .sort((a, b) => a.qScore - b.qScore)
    const minQ = Math.max(65, Math.floor(Math.min(...points.map((p) => p.qScore)) - 3))
    chart.setOption({
      animationDuration: 300,
      grid: { left: 58, right: 34, top: 28, bottom: 44 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'item',
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 11,
        textStyle: { color: '#fff', fontSize: 12 },
        formatter: (params: any) => {
          const p = params.data?.meta
          if (!p) return ''
          const r: LeaderboardEntry = p.row
          const qm: QuantMeta | undefined = p.meta
          return [
            `<b>${r.model.name} · ${r.model.quant}</b>`,
            `设备：${shortDevice(r.hardware.device_name)} (${r.backend.backend_name})`,
            `生成速度：<b>${r.metrics.decode_tps.toFixed(2)} t/s</b>`,
            r.metrics.prefill_tps != null ? `输入速度：${r.metrics.prefill_tps.toFixed(1)} t/s` : '',
            qm ? `精度保留：${qm.quality_score.toFixed(1)} / 100（ΔPPL +${qm.ppl_delta_pct}% · ${qm.tier}）` : '',
            r.model.weight_mib ? `权重体积：${(r.model.weight_mib / 1024).toFixed(2)} GiB` : '',
          ]
            .filter(Boolean)
            .join('<br/>')
        },
      },
      xAxis: {
        type: 'value',
        name: '量化精度保留分（越高越接近 FP16）',
        nameLocation: 'middle',
        nameGap: 28,
        nameTextStyle: { color: '#5b6b82', fontSize: 12 },
        min: minQ,
        max: 100,
        axisLabel: { color: '#68768c', fontSize: 11 },
        splitLine: { lineStyle: { color: '#e6ecf4', type: 'dashed' } },
      },
      yAxis: {
        type: 'value',
        name: '生成速度 (tokens/s)',
        nameTextStyle: { color: '#5b6b82', fontSize: 12 },
        min: 0,
        axisLabel: { color: '#68768c', fontSize: 11 },
        splitLine: { lineStyle: { color: '#e6ecf4', type: 'dashed' } },
      },
      series: [
        {
          name: '量化对比',
          type: 'scatter',
          symbolSize: (val: any) => Math.max(14, Math.min(34, Math.sqrt(val[2] || 600) * 0.42)),
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            position: 'top',
            distance: 6,
            fontSize: 11,
            fontWeight: 600,
            color: '#1e2c43',
            formatter: (p: any) => p.data.meta.row.model.quant,
          },
          data: points.map((p) => ({
            value: [p.qScore, p.row.metrics.decode_tps, p.row.model.weight_mib || 800],
            meta: p,
            itemStyle: {
              color:
                p.row.source === 'local'
                  ? '#00a58c'
                  : p.row.source === 'imported'
                    ? '#d97706'
                    : '#514bdd',
              borderColor: '#fff',
              borderWidth: 2,
            },
          })),
        },
      ],
    })
    const obs = new ResizeObserver(() => chart.resize())
    obs.observe(ref.current)
    return () => {
      obs.disconnect()
      chart.dispose()
    }
  }, [rows, quantMeta])

  if (!rows.length) return null
  return <div className="lb-chart-tall" role="img" aria-label="量化精度与速度帕累托图" ref={ref} />
}

function FrameworkGroupedChart({ rows }: { rows: LeaderboardEntry[] }) {
  const ref = useRef<HTMLDivElement>(null)
  // Deduplicate by (framework, backend, device) keeping fastest entry for crisp comparison
  const seen = new Set<string>()
  const uniqueRows = rows.filter((r) => {
    const k = `${r.backend.framework}|${r.backend.backend_name}|${r.hardware.device_name}`
    if (seen.has(k)) return false
    seen.add(k)
    return true
  })
  const top = uniqueRows.slice(0, 8)
  useEffect(() => {
    if (!ref.current || !top.length) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    const labels = top.map((r) => {
      const dev = shortDevice(r.hardware.device_name).replace(/ \(.*\)$/, '')
      return `${r.backend.framework}·${r.backend.backend_name}\n${dev}`
    })
    chart.setOption({
      animationDuration: 300,
      grid: { left: 58, right: 64, top: 52, bottom: 64 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      legend: { top: 4, left: 'center', textStyle: { color: '#5b6b82', fontSize: 12 } },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 10,
        textStyle: { color: '#fff', fontSize: 12 },
      },
      xAxis: {
        type: 'category',
        data: labels,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: '#475569', fontSize: 11, interval: 0, rotate: 16, margin: 12 },
      },
      yAxis: [
        {
          type: 'value',
          name: 'Decode (t/s)',
          nameTextStyle: { color: '#008f79', fontSize: 11 },
          axisLabel: { color: '#68768c', fontSize: 11 },
          splitLine: { lineStyle: { color: '#e6ecf4', type: 'dashed' } },
        },
        {
          type: 'value',
          name: 'Prefill (t/s)',
          nameTextStyle: { color: '#514bdd', fontSize: 11 },
          axisLabel: { color: '#68768c', fontSize: 11 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: 'Decode 生成 (t/s)',
          type: 'bar',
          yAxisIndex: 0,
          barMaxWidth: 26,
          itemStyle: { color: '#00a58c', borderRadius: [6, 6, 0, 0] },
          data: top.map((r) => Number(r.metrics.decode_tps.toFixed(1))),
        },
        {
          name: 'Prefill 输入 (t/s)',
          type: 'bar',
          yAxisIndex: 1,
          barMaxWidth: 26,
          itemStyle: { color: '#514bdd', borderRadius: [6, 6, 0, 0] },
          data: top.map((r) => (r.metrics.prefill_tps != null ? Number(r.metrics.prefill_tps.toFixed(0)) : 0)),
        },
      ],
    })
    const obs = new ResizeObserver(() => chart.resize())
    obs.observe(ref.current)
    return () => {
      obs.disconnect()
      chart.dispose()
    }
  }, [rows])

  if (!top.length) return null
  return <div className="lb-chart-tall" role="img" aria-label="推理框架与后端性能对比图" ref={ref} />
}

export function Leaderboard({ experiments }: { experiments: Experiment[] }) {
  const [payload, setPayload] = useState<LeaderboardPayload>()
  const [tab, setTab] = useState<ViewTab>('gpu')
  const [sourceFilter, setSourceFilter] = useState<SourceFilter>('all')
  const [metric, setMetric] = useState<MetricKey>('decode_tps')
  const [modelFilter, setModelFilter] = useState<string>('')
  const [deviceFilter, setDeviceFilter] = useState<string>('')
  const [customPrices, setCustomPrices] = useState<Record<string, number>>(loadSavedPrices)
  const [showPublish, setShowPublish] = useState(false)
  const [fitList, setFitList] = useState<FitSummary[]>([])
  const [tuneList, setTuneList] = useState<TuneBrief[]>([])
  const [selectedSourceId, setSelectedSourceId] = useState('')
  const [publishPrice, setPublishPrice] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [toast, setToast] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  async function load() {
    try {
      const data = await api<LeaderboardPayload>('leaderboard')
      setPayload(data)
      setError('')
    } catch (e) {
      setError((e as Error).message)
    }
  }

  useEffect(() => {
    load()
    Promise.all([
      api<FitSummary[]>('fit').catch(() => []),
      api<TuneBrief[]>('tuning').catch(() => []),
    ]).then(([fits, tunes]) => {
      setFitList(fits.filter((f) => f.status === 'completed'))
      setTuneList(tunes.filter((t) => t.status === 'completed'))
    })
  }, [])

  const entries = payload?.entries || []
  const quantMeta = payload?.quant_meta || {}
  const defaultPrices = payload?.default_prices_cny || {}

  function getPrice(entry: LeaderboardEntry): number | null {
    const dev = entry.hardware.device_name
    if (customPrices[dev] && customPrices[dev] > 0) return customPrices[dev]
    if (entry.price_cny && entry.price_cny > 0) return entry.price_cny
    if (defaultPrices[dev] && defaultPrices[dev] > 0) return defaultPrices[dev]
    return null
  }

  function updatePrice(deviceName: string, raw: string) {
    const num = Number(raw)
    const next = { ...customPrices }
    if (!raw.trim() || !Number.isFinite(num) || num <= 0) {
      delete next[deviceName]
    } else {
      next[deviceName] = num
    }
    setCustomPrices(next)
    try {
      localStorage.setItem(PRICE_STORAGE_KEY, JSON.stringify(next))
    } catch {
      // ignore storage quota errors
    }
  }

  const allModels = useMemo(() => {
    const counts = new Map<string, number>()
    entries.forEach((e) => counts.set(e.model.name, (counts.get(e.model.name) || 0) + 1))
    return [...counts.entries()].sort((a, b) => b[1] - a[1]).map(([m]) => m)
  }, [entries])

  // Choose sensible default model when switching to quant/framework/value tabs if current filter has <2 rows
  const effectiveModel = useMemo(() => {
    if (modelFilter) return modelFilter
    if (tab === 'quant' || tab === 'framework') {
      if (allModels.includes('Qwen2.5-7B-Instruct')) return 'Qwen2.5-7B-Instruct'
      return allModels[0] || ''
    }
    return ''
  }, [modelFilter, tab, allModels])

  const baseFiltered = useMemo(() => {
    return entries.filter((e) => {
      if (sourceFilter === 'local' && e.source !== 'local') return false
      if (sourceFilter === 'user' && e.source === 'reference') return false
      if (effectiveModel && e.model.name !== effectiveModel) return false
      return true
    })
  }, [entries, sourceFilter, effectiveModel])

  const devicesForQuant = useMemo(() => {
    const counts = new Map<string, Set<string>>()
    baseFiltered.forEach((e) => {
      if (!counts.has(e.hardware.device_name)) counts.set(e.hardware.device_name, new Set())
      counts.get(e.hardware.device_name)!.add(e.model.quant)
    })
    return [...counts.entries()]
      .sort((a, b) => b[1].size - a[1].size)
      .map(([d]) => d)
  }, [baseFiltered])

  const effectiveQuantDevice = useMemo(() => {
    if (tab !== 'quant') return ''
    if (deviceFilter === '__all__') return ''
    if (deviceFilter && devicesForQuant.includes(deviceFilter)) return deviceFilter
    return devicesForQuant[0] || ''
  }, [tab, deviceFilter, devicesForQuant])

  const activeRows = useMemo(() => {
    let rows = [...baseFiltered]
    if (tab === 'cpu') {
      rows = rows.filter((r) => r.hardware.device_type === 'cpu')
      rows.sort((a, b) => (b.metrics[metric] || 0) - (a.metrics[metric] || 0))
    } else if (tab === 'gpu') {
      rows = rows.filter((r) => r.hardware.device_type === 'gpu')
      rows.sort((a, b) => (b.metrics[metric] || 0) - (a.metrics[metric] || 0))
    } else if (tab === 'quant') {
      if (effectiveQuantDevice) {
        rows = rows.filter((r) => r.hardware.device_name === effectiveQuantDevice)
      }
      rows.sort((a, b) => (a.model.bits_per_weight || 99) - (b.model.bits_per_weight || 99))
    } else if (tab === 'framework') {
      rows.sort((a, b) => b.metrics.decode_tps - a.metrics.decode_tps)
    } else if (tab === 'value') {
      rows = rows.filter((r) => getPrice(r) != null)
      rows.sort((a, b) => {
        const va = (a.metrics.decode_tps / (getPrice(a) || 1)) * 1000
        const vb = (b.metrics.decode_tps / (getPrice(b) || 1)) * 1000
        return vb - va
      })
    }
    return rows
  }, [baseFiltered, tab, metric, effectiveQuantDevice, customPrices])

  const publishable = useMemo(() => {
    const items: { id: string; label: string }[] = []
    fitList.forEach((f) => {
      items.push({
        id: f.id,
        label: `模型适配 ${f.id} · ${f.config.device} · ${f.config.models.length} 个模型 · ${date(f.started)}`,
      })
    })
    tuneList.forEach((t) => {
      items.push({
        id: t.id,
        label: `自动调优 ${t.id} · ${t.done} 次测试 · ${date(t.started)}`,
      })
    })
    experiments
      .filter((e) => e.status === 'completed' && e.summary.length > 0)
      .forEach((e) => {
        items.push({
          id: e.id,
          label: `E001 ${e.id} · ${modelName(e.model)} · ${date(e.started)}`,
        })
      })
    return items
  }, [fitList, tuneList, experiments])

  useEffect(() => {
    if (!selectedSourceId && publishable.length > 0) {
      setSelectedSourceId(publishable[0].id)
    }
  }, [publishable, selectedSourceId])

  async function publishSelected() {
    if (!selectedSourceId) return
    setBusy(true)
    setError('')
    setToast('')
    try {
      const price = publishPrice.trim() ? Number(publishPrice) : undefined
      const res = await api<{ added: number; updated: number }>('leaderboard/publish', {
        source_id: selectedSourceId,
        ...(price && price > 0 ? { price_cny: price } : {}),
      })
      setToast(`已脱敏发布 ${res.added + res.updated} 条实测记录（新增 ${res.added}，更新 ${res.updated}）`)
      setShowPublish(false)
      await load()
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  async function removeEntry(id: string) {
    setError('')
    try {
      await api('leaderboard/' + encodeURIComponent(id) + '/delete', {})
      setToast('已删除该条本地/导入记录')
      await load()
    } catch (e) {
      setError((e as Error).message)
    }
  }

  async function handleImport(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0]
    event.target.value = ''
    if (!file) return
    setBusy(true)
    setError('')
    setToast('')
    try {
      const text = await file.text()
      const parsed = JSON.parse(text)
      const list = Array.isArray(parsed) ? parsed : parsed?.entries
      if (!Array.isArray(list) || !list.length) {
        throw new Error('文件中没有可导入的 entries 记录')
      }
      const res = await api<{ imported: number; skipped: number }>('leaderboard/import', { entries: list })
      setToast(`成功导入 ${res.imported} 条记录${res.skipped ? `（跳过 ${res.skipped} 条）` : ''}`)
      await load()
    } catch (e) {
      setError('导入失败：' + (e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const maxBarVal = useMemo(() => {
    if (!activeRows.length) return 1
    if (tab === 'value') {
      return Math.max(...activeRows.map((r) => (r.metrics.decode_tps / (getPrice(r) || 1)) * 1000)) || 1
    }
    return Math.max(...activeRows.map((r) => r.metrics[metric] || r.metrics.decode_tps)) || 1
  }, [activeRows, tab, metric, customPrices])

  const topEntry = activeRows[0]
  const localBest = activeRows.find((r) => r.source === 'local')

  return (
    <>
      <div className="card pad lb-bar">
        <div className="row space wrap">
          <div className="lb-tabs">
            {TABS.map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                className={tab === key ? 'on' : ''}
                aria-pressed={tab === key}
                onClick={() => {
                  setTab(key)
                  if (key !== 'quant') setDeviceFilter('')
                }}
              >
                <Icon size={15} />
                {label}
              </button>
            ))}
          </div>
          <div className="row wrap">
            <button className="primary" onClick={() => setShowPublish(!showPublish)}>
              <Share2 size={15} />
              发布本机实测
            </button>
            <button onClick={() => fileRef.current?.click()} disabled={busy}>
              <Upload size={15} />
              导入脱敏包
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".json,application/json"
              style={{ display: 'none' }}
              onChange={handleImport}
            />
            <a className="btn" href="/api/leaderboard/export" download>
              <Download size={15} />
              导出分享包
            </a>
          </div>
        </div>

        <div className="row space wrap lb-filters">
          <div className="row wrap">
            <select
              aria-label="按模型筛选"
              value={modelFilter}
              onChange={(e) => setModelFilter(e.target.value)}
            >
              <option value="">
                {tab === 'quant' || tab === 'framework'
                  ? `默认模型 · ${effectiveModel || '全部'}`
                  : `全部模型 (${allModels.length})`}
              </option>
              {allModels.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
            {tab === 'quant' && devicesForQuant.length > 1 && (
              <select
                aria-label="按设备筛选"
                value={effectiveQuantDevice || '__all__'}
                onChange={(e) => setDeviceFilter(e.target.value)}
              >
                <option value="__all__">全部设备 ({devicesForQuant.length})</option>
                {devicesForQuant.map((d) => (
                  <option key={d} value={d}>
                    {shortDevice(d)}
                  </option>
                ))}
              </select>
            )}
            {(tab === 'cpu' || tab === 'gpu') && (
              <div className="switch">
                <button
                  className={metric === 'decode_tps' ? 'on' : ''}
                  onClick={() => setMetric('decode_tps')}
                >
                  生成 Decode
                </button>
                <button
                  className={metric === 'prefill_tps' ? 'on' : ''}
                  onClick={() => setMetric('prefill_tps')}
                >
                  输入 Prefill
                </button>
              </div>
            )}
          </div>
          <div className="switch">
            <button className={sourceFilter === 'all' ? 'on' : ''} onClick={() => setSourceFilter('all')}>
              全部 ({entries.length})
            </button>
            <button className={sourceFilter === 'user' ? 'on' : ''} onClick={() => setSourceFilter('user')}>
              本机与导入 ({(payload?.counts.local || 0) + (payload?.counts.imported || 0)})
            </button>
            <button className={sourceFilter === 'local' ? 'on' : ''} onClick={() => setSourceFilter('local')}>
              仅本机 ({payload?.counts.local || 0})
            </button>
          </div>
        </div>

        {showPublish && (
          <div className="lb-publish-box">
            <b>选择本机已完成实验进行脱敏发布</b>
            <p>自动移除文件路径、主机名与用户名，仅保留硬件规格、模型与实测吞吐指标。</p>
            {publishable.length ? (
              <div className="row wrap">
                <select
                  aria-label="选择要发布的实验"
                  value={selectedSourceId}
                  onChange={(e) => setSelectedSourceId(e.target.value)}
                >
                  {publishable.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.label}
                    </option>
                  ))}
                </select>
                <input
                  type="number"
                  min={1}
                  placeholder="硬件参考价 ￥（可选）"
                  value={publishPrice}
                  onChange={(e) => setPublishPrice(e.target.value)}
                />
                <button className="primary" disabled={busy || !selectedSourceId} onClick={publishSelected}>
                  {busy ? '发布中…' : '确认脱敏发布'}
                </button>
              </div>
            ) : (
              <p>暂无已完成的实测记录，先去「模型适配」或「基准测试」跑一次即可发布。</p>
            )}
          </div>
        )}
      </div>

      {error && <div className="error">{error}</div>}
      {toast && <div className="lb-toast">{toast}</div>}

      <section className="lb-stats">
        <div className="card lb-stat">
          <small>当前榜单条目</small>
          <strong>{activeRows.length}</strong>
          <div className="sub">
            本机 {payload?.counts.local || 0} · 导入 {payload?.counts.imported || 0} · 参考{' '}
            {payload?.counts.reference || 0}
          </div>
        </div>
        <div className="card lb-stat">
          <small>{tab === 'value' ? '性价比榜首' : '当前榜首'}</small>
          <strong>
            {topEntry
              ? tab === 'value'
                ? `${((topEntry.metrics.decode_tps / (getPrice(topEntry) || 1)) * 1000).toFixed(1)} t/s·千￥`
                : `${(topEntry.metrics[metric] ?? topEntry.metrics.decode_tps).toFixed(1)} t/s`
              : '—'}
          </strong>
          <div className="sub" title={topEntry?.hardware.device_name}>
            {topEntry ? `${shortDevice(topEntry.hardware.device_name)} · ${topEntry.model.quant}` : '暂无数据'}
          </div>
        </div>
        <div className="card lb-stat">
          <small>本机最高表现</small>
          <strong>
            {localBest
              ? tab === 'value'
                ? `${((localBest.metrics.decode_tps / (getPrice(localBest) || 1)) * 1000).toFixed(1)} t/s·千￥`
                : `${(localBest.metrics[metric] ?? localBest.metrics.decode_tps).toFixed(1)} t/s`
              : '未发布'}
          </strong>
          <div className="sub">
            {localBest
              ? `${shortDevice(localBest.hardware.device_name)} · ${localBest.model.name}`
              : '点击右上角发布本机实测'}
          </div>
        </div>
        <div className="card lb-stat">
          <small>覆盖模型 / 引擎</small>
          <strong>
            {allModels.length} / {new Set(entries.map((e) => `${e.backend.framework}·${e.backend.backend_name}`)).size}
          </strong>
          <div className="sub">支持跨机 JSON 脱敏合并</div>
        </div>
      </section>

      {activeRows.length > 0 && (
        <section className="card pad section-gap">
          <div className="row space wrap">
            <div>
              <h2>
                {tab === 'cpu' && 'CPU 推理速度排行'}
                {tab === 'gpu' && '显卡推理速度排行'}
                {tab === 'quant' && `量化方案精度与速度帕累托图 · ${effectiveModel || '全部模型'}`}
                {tab === 'framework' && `推理框架与后端对比 · ${effectiveModel || '全部模型'}`}
                {tab === 'value' && '硬件推理性价比排行（每千元生成速度）'}
              </h2>
              <p>
                {tab === 'quant'
                  ? '越靠右上角代表精度保留越高且速度越快，气泡面积对应权重体积。'
                  : tab === 'value'
                    ? '按 Decode t/s ÷ (参考价 / 1000) 计算，可在下表直接修改任意设备参考价实时重算。'
                    : '绿色为本机实测，橙色为社区导入，靛蓝为参考基准。'}
              </p>
            </div>
            <div className="legend row wrap">
              <span>
                <i style={{ background: '#00a58c' }} />
                本机实测
              </span>
              <span>
                <i style={{ background: '#d97706' }} />
                社区导入
              </span>
              <span>
                <i style={{ background: '#514bdd' }} />
                参考基准
              </span>
            </div>
          </div>

          {(tab === 'cpu' || tab === 'gpu') && (
            <RankingBarChart
              rows={activeRows}
              metric={metric === 'decode_tps' ? '生成速度 Decode' : '输入速度 Prefill'}
              unit="t/s"
              labelFn={(r) =>
                `${r.source === 'local' ? '★ ' : ''}${shortDevice(r.hardware.device_name)} · ${
                  effectiveModel ? r.model.quant : `${shortModel(r.model.name)} ${r.model.quant}`
                }`
              }
              valueFn={(r) => r.metrics[metric] || 0}
            />
          )}
          {tab === 'quant' && <QuantScatterChart rows={activeRows} quantMeta={quantMeta} />}
          {tab === 'framework' && <FrameworkGroupedChart rows={activeRows} />}
          {tab === 'value' && (
            <RankingBarChart
              rows={activeRows}
              metric="性价比"
              unit="t/s per 千元"
              labelFn={(r) =>
                `${r.source === 'local' ? '★ ' : ''}${shortDevice(r.hardware.device_name)} · ${r.model.name.replace('-Instruct', '')}`
              }
              valueFn={(r) => (r.metrics.decode_tps / (getPrice(r) || 1)) * 1000}
            />
          )}
        </section>
      )}

      <section className="card table-card section-gap">
        <div className="scroll">
          <table className="lb-table">
            <thead>
              <tr>
                <th>#</th>
                <th>设备</th>
                <th>模型 · 量化</th>
                <th>框架 / 后端</th>
                {tab === 'quant' && <th>精度保留 · ΔPPL</th>}
                <th>输入 (t/s)</th>
                <th>生成 (t/s)</th>
                <th>峰值内存 / 显存</th>
                {tab === 'value' && <th>参考价 (￥)</th>}
                {tab === 'value' && <th>性价比 (t/s·千￥)</th>}
                <th>来源</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {activeRows.map((row, idx) => {
                const price = getPrice(row)
                const valueScore = price ? (row.metrics.decode_tps / price) * 1000 : null
                const barVal =
                  tab === 'value' ? valueScore || 0 : row.metrics[metric] ?? row.metrics.decode_tps
                const qm = quantMeta[row.model.quant]
                return (
                  <tr key={row.id} className={row.source === 'local' ? 'is-local' : ''}>
                    <td>
                      <span className={'lb-rank ' + (idx < 3 ? 'r' + (idx + 1) : '')}>{idx + 1}</span>
                    </td>
                    <td>
                      <div className="lb-dev">
                        <b title={row.hardware.device_name}>{shortDevice(row.hardware.device_name)}</b>
                        <small>
                          {row.hardware.device_type === 'gpu'
                            ? [
                                row.hardware.vram_gib ? row.hardware.vram_gib + ' GiB VRAM' : '',
                                row.hardware.os_family,
                              ]
                                .filter(Boolean)
                                .join(' · ')
                            : [
                                row.hardware.cpu_threads ? row.hardware.cpu_threads + 'T' : '',
                                row.hardware.memory_bw_gbs ? row.hardware.memory_bw_gbs + ' GB/s' : '',
                                row.hardware.os_family,
                              ]
                                .filter(Boolean)
                                .join(' · ')}
                        </small>
                      </div>
                    </td>
                    <td>
                      <div className="lb-dev">
                        <b>{row.model.name}</b>
                        <small>
                          {row.model.quant}
                          {row.model.weight_mib ? ` · ${(row.model.weight_mib / 1024).toFixed(2)} GiB` : ''}
                        </small>
                      </div>
                    </td>
                    <td>
                      <div className="lb-dev">
                        <b>{row.backend.framework}</b>
                        <small>
                          {row.backend.backend_name}
                          {row.backend.engine_version ? ' · ' + row.backend.engine_version : ''}
                        </small>
                      </div>
                    </td>
                    {tab === 'quant' && (
                      <td>
                        <div className="lb-dev">
                          <b>{qm ? qm.quality_score.toFixed(1) + ' / 100' : '—'}</b>
                          <small>
                            {qm
                              ? `ΔPPL +${qm.ppl_delta_pct}% · ${qm.tier}`
                              : row.model.bits_per_weight
                                ? row.model.bits_per_weight + ' bpw'
                                : '—'}
                          </small>
                        </div>
                      </td>
                    )}
                    <td>{row.metrics.prefill_tps != null ? row.metrics.prefill_tps.toFixed(1) : '—'}</td>
                    <td>
                      <b>{row.metrics.decode_tps.toFixed(2)}</b>
                      {tab !== 'value' && (
                        <div className={'lb-bar-mini ' + row.source}>
                          <i style={{ width: Math.min(100, (barVal / maxBarVal) * 100) + '%' }} />
                        </div>
                      )}
                    </td>
                    <td>
                      <small>
                        {row.metrics.peak_ram_mib ? `${row.metrics.peak_ram_mib.toFixed(0)} MiB` : '—'}
                        {row.metrics.peak_vram_mib ? ` / ${row.metrics.peak_vram_mib.toFixed(0)} MiB` : ''}
                      </small>
                    </td>
                    {tab === 'value' && (
                      <td>
                        <input
                          className="lb-price-input"
                          type="number"
                          min={1}
                          aria-label={row.hardware.device_name + ' 参考价'}
                          value={customPrices[row.hardware.device_name] ?? price ?? ''}
                          onChange={(e) => updatePrice(row.hardware.device_name, e.target.value)}
                        />
                      </td>
                    )}
                    {tab === 'value' && (
                      <td>
                        <b>{valueScore != null ? valueScore.toFixed(1) : '—'}</b>
                        <div className={'lb-bar-mini ' + row.source}>
                          <i style={{ width: Math.min(100, (barVal / maxBarVal) * 100) + '%' }} />
                        </div>
                      </td>
                    )}
                    <td>
                      <span className={'lb-src ' + row.source}>{SOURCE_LABELS[row.source]}</span>
                    </td>
                    <td>
                      {row.source !== 'reference' && (
                        <button
                          className="icon"
                          title="删除此记录"
                          aria-label="删除此记录"
                          onClick={() => removeEntry(row.id)}
                        >
                          <Trash2 size={15} />
                        </button>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        {!activeRows.length && (
          <div className="empty">当前筛选条件下暂无记录，可切换模型筛选或发布本机实测。</div>
        )}
      </section>
    </>
  )
}
