import { memo, useEffect, useRef, useState } from 'react'
import { init, use, type ECharts, type EChartsCoreOption } from 'echarts/core'
import { BarChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import { Activity, Cpu } from 'lucide-react'
import { cacheFmt, kibFmt } from './api'
import { MetricHelp } from './MetricDocs'
import { weightSeries } from './quantRoofline'
import { useWeightReferences } from './WeightReferences'
import type {
  GpuAnalysis,
  GpuDevice,
  GpuProfile,
  GpuRun,
  GpuSample,
  HybridAnalysis,
} from './gpuApi'

use([BarChart, LineChart, ScatterChart, GridComponent, LegendComponent, MarkLineComponent, TooltipComponent, SVGRenderer])

export function fmt(n: number | null | undefined, unit = '', digits = 1) {
  return n == null || !Number.isFinite(n) ? '—' : n.toFixed(digits) + unit
}

const colors = ['#514bdd', '#008f79', '#d97706', '#347bd8', '#9333ea']
const precColors: Record<string, string> = {
  FP32: '#1b2c47',
  TF32: '#347bd8',
  FP16: '#008f79',
  BF16: '#514bdd',
  INT8: '#d97706',
  INT4: '#be185d',
}
const gridLine = { lineStyle: { color: '#e5ebf2', type: 'dashed' } }

const PCIE_PER_LANE: Record<number, number> = { 1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.56 }
function pcieTheory(gen?: number | null, width?: number | null) {
  if (!gen || !width) return null
  const rate = PCIE_PER_LANE[Math.round(gen)]
  return rate ? +(rate * width).toFixed(2) : null
}

function Plot({ label, options, tall }: { label: string; options: EChartsCoreOption; tall?: boolean }) {
  const element = useRef<HTMLDivElement>(null)
  const chart = useRef<ECharts | null>(null)
  useEffect(() => {
    const instance = init(element.current!, undefined, { renderer: 'svg' })
    chart.current = instance
    const observer = new ResizeObserver(() => instance.resize())
    observer.observe(element.current!)
    return () => {
      observer.disconnect()
      instance.dispose()
      chart.current = null
    }
  }, [])
  useEffect(() => {
    chart.current?.setOption({
      animation: false,
      color: colors,
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif', color: '#63738a' },
      grid: { left: 10, right: 14, top: 48, bottom: tall ? 38 : 10, containLabel: true },
      legend: { type: 'scroll', top: 6, itemWidth: 14, itemHeight: 8, textStyle: { color: '#475974', fontSize: 12 } },
      tooltip: { trigger: 'axis', confine: true, backgroundColor: '#172438', borderWidth: 0, textStyle: { color: '#fff', fontSize: 12 } },
      ...options,
    }, { replaceMerge: ['series', 'yAxis', 'xAxis'] })
  }, [options])
  return <div role="img" className={tall ? 'chart tall' : 'chart'} aria-label={label} ref={element} />
}

const valueAxis = { type: 'value', min: 0, splitNumber: 4, splitLine: gridLine }
const line = { type: 'line', symbol: 'circle', symbolSize: 6, lineStyle: { width: 2.3 } }

function pcie(gen?: number | null, width?: number | null) {
  return gen && width ? 'Gen ' + gen + ' × ' + width : '—'
}

export function Telemetry({ sample }: { sample?: GpuSample }) {
  const [history, setHistory] = useState<GpuSample[]>([])
  const [view, setView] = useState<'util' | 'power' | 'clock'>('util')
  useEffect(() => {
    if (!sample) return
    setHistory((prev) => prev.at(-1)?.timestamp === sample.timestamp ? prev : [...prev.slice(-59), sample])
  }, [sample])
  if (!sample) return <div className="banner">暂时无法读取设备状态，等待下一次采样。</div>

  const usedGib = sample.memory_used_mib == null ? null : sample.memory_used_mib / 1024
  const totalGib = sample.memory_total_mib == null ? null : sample.memory_total_mib / 1024
  const throttleText =
    sample.throttled == null ? '未知' : sample.throttled ? (sample.throttle_reasons?.join('、') || '限频中') : '正常'
  const cards: [string, string, string, boolean?][] = [
    ['GPU 利用率', fmt(sample.util_pct, '%', 0), '显存控制器 ' + fmt(sample.memory_util_pct, '%', 0)],
    ['显存占用', usedGib != null && totalGib != null ? `${usedGib.toFixed(1)} / ${totalGib.toFixed(0)} GiB` : fmt(usedGib, ' GiB', 2),
      '剩余 ' + fmt(sample.memory_free_mib == null ? null : sample.memory_free_mib / 1024, ' GiB', 2)],
    ['实时功耗', fmt(sample.power_w, ' W'), sample.power_limit_w && sample.power_w != null
      ? `功耗墙占比 ${(100 * sample.power_w / sample.power_limit_w).toFixed(0)}%` : '整卡传感器'],
    ['GPU 温度', fmt(sample.temperature_c, ' °C', 0), sample.temperature_c != null && sample.temperature_c >= 82 ? '温度偏高' : '散热正常',
      sample.temperature_c != null && sample.temperature_c >= 82],
    ['核心频率', fmt(sample.core_mhz, ' MHz', 0), '核心时钟'],
    ['显存频率', fmt(sample.memory_mhz, ' MHz', 0), '显存时钟'],
    ['功耗限制', fmt(sample.power_limit_w, ' W', 0), 'PCIe ' + pcie(sample.pcie_gen, sample.pcie_width)],
    ['降频状态', sample.throttled ? '受限' : sample.throttled === false ? '正常' : '未知', throttleText, !!sample.throttled],
  ]

  const series =
    view === 'power'
      ? [
          { name: '功耗 (W)', data: history.map((s) => s.power_w) },
          { name: '温度 (°C)', data: history.map((s) => s.temperature_c), yAxisIndex: 1 },
        ]
      : view === 'clock'
        ? [
            { name: '核心频率 (MHz)', data: history.map((s) => s.core_mhz) },
            { name: '显存频率 (MHz)', data: history.map((s) => s.memory_mhz), yAxisIndex: 1 },
          ]
        : [
            { name: 'GPU 利用率 (%)', data: history.map((s) => s.util_pct) },
            {
              name: '显存占用 (%)',
              data: history.map((s) =>
                s.memory_used_mib != null && s.memory_total_mib
                  ? +(100 * s.memory_used_mib / s.memory_total_mib).toFixed(1)
                  : null,
              ),
            },
          ]

  const yAxis =
    view === 'power'
      ? [
          { ...valueAxis, axisLabel: { formatter: '{value} W' } },
          { ...valueAxis, splitLine: { show: false }, axisLabel: { formatter: '{value} °C' } },
        ]
      : view === 'clock'
        ? [
            { ...valueAxis, axisLabel: { formatter: '{value}' }, name: '核心 MHz' },
            { ...valueAxis, splitLine: { show: false }, axisLabel: { formatter: '{value}' }, name: '显存 MHz' },
          ]
        : [{ ...valueAxis, max: 100, axisLabel: { formatter: '{value}%' } }]

  return (
    <section className="card pad">
      <div className="row space wrap">
        <h2 className="row"><Activity size={18} className="accent-icon" />GPU 运行状态监控 <MetricHelp id="gpu_telemetry_scope" /></h2>
        <div className="row wrap">
          <small>{sample.source.toUpperCase()} · {new Date(sample.timestamp * 1000).toLocaleTimeString('zh-CN')}</small>
          <div className="switch">
            <button aria-pressed={view === 'util'} className={view === 'util' ? 'on' : ''} onClick={() => setView('util')}>利用率与显存</button>
            <button aria-pressed={view === 'power'} className={view === 'power' ? 'on' : ''} onClick={() => setView('power')}>功耗与温度</button>
            <button aria-pressed={view === 'clock'} className={view === 'clock' ? 'on' : ''} onClick={() => setView('clock')}>频率曲线</button>
          </div>
        </div>
      </div>
      <div className="gpu-status-grid">
        {cards.map(([label, value, hint, warn]) => (
          <div className={'gpu-stat-card' + (warn ? ' warn' : '')} key={label}>
            <small>{label}</small>
            <strong>{value}</strong>
            <small className={warn ? 'gpu-warn' : ''}>{hint}</small>
          </div>
        ))}
      </div>
      <Plot
        key={view}
        label="GPU 实时运行状态随时间变化曲线"
        options={{
          xAxis: { type: 'time', axisLabel: { formatter: '{HH}:{mm}:{ss}', hideOverlap: true } },
          yAxis,
          series: series.map((s) => ({
            ...line,
            ...s,
            showSymbol: history.length < 3,
            data: s.data.map((v, i) => [history[i].timestamp * 1000, v]),
          })),
        }}
      />
    </section>
  )
}

export function Architecture({ device, profile }: { device?: GpuDevice; profile?: GpuProfile }) {
  const d = profile?.device
  const feat = d?.features
  const cc = d?.compute_capability || device?.compute_capability
  const sm = cc ? Math.round(parseFloat(cc) * 10) : 0
  const featureBadges: [string, boolean][] = feat
    ? [
        ['CUDA', !!feat.cuda],
        ['Tensor Core' + (d?.tensor_core_gen ? ` (${d.tensor_core_gen})` : ''), !!feat.tensor_core],
        ['FP16', !!feat.fp16],
        ['TF32', !!feat.tf32],
        ['BF16', !!feat.bf16],
        ['INT8 DP4A', !!feat.int8],
        ['FP8', !!feat.fp8],
        ['FlashAttention', !!feat.flash_attn],
      ]
    : sm
      ? [
          ['CUDA', true],
          ['Tensor Core', sm >= 70],
          ['FP16', sm >= 53],
          ['TF32', sm >= 80],
          ['BF16', sm >= 80],
          ['INT8', sm >= 61],
          ['FP8', sm >= 89],
        ]
      : []

  const rows = [
    ['GPU 架构', d?.architecture || device?.architecture],
    ['Compute Capability', cc ? `SM ${cc}` : null],
    ['流式多处理器 (SM)', d?.sm_count],
    ['CUDA Core', device?.cuda_cores ?? d?.cuda_cores],
    ['Tensor Core', d?.tensor_cores != null ? `${d.tensor_cores}${d.tensor_core_gen ? ` (${d.tensor_core_gen})` : ''}` : null],
    ['Warp 大小', fmt(d?.warp_size, ' 线程', 0)],
    ['L2 缓存容量', d?.l2_bytes ? cacheFmt(d.l2_bytes) : null],
    ['每 SM 共享内存', d?.shared_mem_per_sm_bytes ? cacheFmt(d.shared_mem_per_sm_bytes) : null],
    ['显存位宽', fmt(d?.memory_bus_bits ?? device?.memory_bus_width_bits, ' bit', 0)],
    ['理论显存带宽', fmt(profile?.summary.theoretical_bw_gbs ?? device?.theoretical_bw_gbs, ' GB/s')],
    ['可见显存容量', fmt(d?.total_bytes ? d.total_bytes / 2 ** 30 : device?.memory_total_mib ? device.memory_total_mib / 1024 : null, ' GiB', 2)],
    ['最大 PCIe 规格', pcie(device?.pcie_max_gen, device?.pcie_max_width)],
    ['最高核心频率', fmt(device?.max_core_mhz ?? d?.max_clock_mhz, ' MHz', 0)],
    ['显存标称频率', fmt(d?.memory_clock_mhz ?? device?.max_memory_mhz, ' MHz', 0)],
    ['NVIDIA 驱动版本', device?.driver_version],
    ['CUDA Driver / Runtime', d ? `${d.driver_version} / ${d.runtime_version ?? '—'}` : null],
  ]
  return (
    <section className="card pad">
      <div className="row space wrap">
        <h2 className="row"><Cpu size={18} className="accent-icon" />GPU 架构、SM 与 Tensor Core <MetricHelp id="sm_tensor_core" /></h2>
        <span className="tag">{d?.name || device?.name}</span>
      </div>
      {featureBadges.length > 0 && (
        <div className="simd-grid section-gap">
          {featureBadges.map(([name, ok]) => (
            <span key={name} className={'simd-pill ' + (ok ? 'on' : 'off')}>
              {ok ? '✓' : '×'} {name}
            </span>
          ))}
        </div>
      )}
      {!d && <small>运行硬件微基准后补充完整规格</small>}
      <div className="gpu-specs">
        {rows.map(([label, value]) => (
          <div className="row space wrap" key={label}><small>{label}</small><b>{value ?? '—'}</b></div>
        ))}
      </div>
      <div className="formula-strip row wrap">
        <small>PCI 总线 {d?.pci_bus_id || device?.pci_bus_id || '—'}</small>
        <small>UUID · {d?.uuid || device?.uuid}</small>
      </div>
    </section>
  )
}

function peaks(p: GpuProfile) {
  const result = new Map<string, GpuProfile['compute'][number]>()
  for (const row of p.compute) {
    if (row.rate > (result.get(row.precision)?.rate ?? 0)) result.set(row.precision, row)
  }
  const order = ['FP32', 'TF32', 'FP16', 'BF16', 'INT8', 'INT4']
  const list = [...result.values()]
  return list.sort((a, b) => {
    const ia = order.indexOf(a.precision)
    const ib = order.indexOf(b.precision)
    return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib)
  })
}

export const Roofline = memo(function Roofline({ profile, analysis }: {
  profile: GpuProfile
  analysis?: GpuAnalysis
}) {
  const allPeaks = peaks(profile)
  const fp = allPeaks.filter((r) => r.unit === 'TFLOP/s')
  const [enabled, setEnabled] = useState<string[]>([])
  const [showTheory, setShowTheory] = useState(true)

  const activePrecs = enabled.length
    ? fp.filter((r) => enabled.includes(r.precision))
    : fp
  const shown = activePrecs.length ? activePrecs : fp

  const bw = profile.summary.measured_read_gbs
  const theoryBw = profile.summary.theoretical_bw_gbs
  const primaryCeil = shown.find((r) => r.precision === 'FP16') ?? shown.find((r) => r.precision === 'FP32') ?? shown[0]
  const { visible, controls } = useWeightReferences(
    bw, primaryCeil?.rate, 'TFLOP/s', primaryCeil?.precision,
  )
  if (!bw || !fp.length) return <div className="banner">快照缺少持续读带宽或浮点矩阵算力，无法绘制 Roofline。</div>

  const toggle = (prec: string) => {
    const cur = shown.map((r) => r.precision)
    if (cur.includes(prec)) {
      if (cur.length <= 1) return
      setEnabled(cur.filter((x) => x !== prec))
    } else {
      setEnabled([...cur, prec])
    }
  }

  const points = (analysis?.points ?? []).filter((p) => p.intensity > 0 && p.tflops > 0)
  const decodePts = points.filter((p) => p.phase === 'decode')
  const prefillPts = points.filter((p) => p.phase === 'prefill')
  const ridges = shown.map((c) => c.rate * 1000 / bw)
  const rawMinX = Math.min(0.5, ...ridges.map((r) => r / 12), ...points.map((p) => p.intensity / 2))
  const rawMaxX = Math.max(1024, ...ridges.map((r) => r * 8), ...points.map((p) => p.intensity * 2))
  const rawMaxY = Math.max(...shown.map((c) => c.rate), ...points.map((p) => p.tflops)) * 1.45
  const rawMinY = Math.min(0.1, ...points.map((p) => p.tflops * 0.6), ...visible.map((r) => r.rate * 0.6))
  const minX = Math.pow(10, Math.floor(Math.log10(Math.max(0.1, rawMinX))))
  const maxX = Math.pow(10, Math.ceil(Math.log10(Math.max(10, rawMaxX))))
  const minY = Math.pow(10, Math.floor(Math.log10(rawMinY)))
  const maxY = Math.pow(10, Math.ceil(Math.log10(Math.max(1, rawMaxY))))

  const primaryRidge = primaryCeil.rate * 1000 / bw

  const series: any[] = []
  if (showTheory && theoryBw && theoryBw > bw) {
    const topRate = Math.max(...shown.map((c) => c.rate))
    const thRidge = topRate * 1000 / theoryBw
    series.push({
      name: `理论显存带宽 (${theoryBw.toFixed(0)} GB/s)`,
      type: 'line',
      showSymbol: false,
      lineStyle: { color: '#9aa8be', width: 1.5, type: 'dashed' },
      data: [[minX, theoryBw * minX / 1000], [Math.min(thRidge, maxX), Math.min(topRate, theoryBw * maxX / 1000)]],
    })
  }
  for (const c of shown) {
    const ridge = c.rate * 1000 / bw
    const isPrimary = c.precision === primaryCeil.precision
    series.push({
      name: `${c.precision} (${c.rate.toFixed(1)} TFLOP/s)`,
      type: 'line',
      showSymbol: false,
      lineStyle: { color: precColors[c.precision] || '#1b2c47', width: isPrimary ? 2.8 : 1.9 },
      markLine: isPrimary
        ? {
            silent: true,
            symbol: 'none',
            lineStyle: { color: '#d97706', type: 'dotted', width: 1.5 },
            label: {
              formatter: `${c.precision} 拐点 I*=${ridge.toFixed(1)}`,
              color: '#b45309',
              backgroundColor: '#ffffffeb',
              padding: [2, 6],
              borderRadius: 4,
              fontSize: 11,
              position: 'insideStartTop',
            },
            data: [{ xAxis: ridge }],
          }
        : undefined,
      data: [[minX, bw * minX / 1000], [ridge, c.rate], [maxX, c.rate]],
    })
  }
  series.push(...weightSeries(visible, minY))
  if (decodePts.length) {
    series.push({
      name: 'Decode 工作点',
      type: 'scatter',
      symbolSize: (_: unknown, p: any) => (p.data.is_best ? 14 : 9),
      itemStyle: { color: '#00a58c', borderColor: '#fff', borderWidth: 2 },
      labelLayout: { hideOverlap: true },
      label: {
        show: true,
        position: 'right',
        distance: 8,
        fontSize: 11,
        fontWeight: 600,
        color: '#047864',
        backgroundColor: '#ffffffde',
        padding: [1, 4],
        borderRadius: 3,
        formatter: (p: any) => (p.data.is_best ? (p.data.batch ? `Decode · B${p.data.batch}` : 'Decode') : ''),
      },
      data: decodePts.map((p) => ({ value: [p.intensity, p.tflops], ...p })),
    })
  }
  if (prefillPts.length) {
    series.push({
      name: 'Prefill 工作点',
      type: 'scatter',
      symbolSize: (_: unknown, p: any) => (p.data.is_best ? 14 : 9),
      itemStyle: { color: '#514bdd', borderColor: '#fff', borderWidth: 2 },
      labelLayout: { hideOverlap: true },
      label: {
        show: true,
        position: 'top',
        distance: 9,
        fontSize: 11,
        fontWeight: 600,
        color: '#4338ca',
        backgroundColor: '#ffffffde',
        padding: [1, 4],
        borderRadius: 3,
        formatter: (p: any) => (p.data.batch ? `B${p.data.batch}` : 'Prefill'),
      },
      data: prefillPts.map((p) => ({ value: [p.intensity, p.tflops], ...p })),
    })
  }

  return (
    <section className="card pad">
      <div className="row space wrap">
        <h2 className="row">GPU 多精度 Roofline 性能模型 <MetricHelp id="ridge_point" /></h2>
        <div className="roofline-toggles row wrap">
          {fp.map((c) => {
            const on = shown.some((x) => x.precision === c.precision)
            return (
              <button
                key={c.precision}
                type="button"
                aria-pressed={on}
                className={'prec-chip ' + (on ? 'on' : '')}
                style={on ? { borderColor: precColors[c.precision], color: precColors[c.precision] } : undefined}
                onClick={() => toggle(c.precision)}
              >
                {c.precision}
              </button>
            )
          })}
          {theoryBw && (
            <button type="button" aria-pressed={showTheory} className={'prec-chip ' + (showTheory ? 'on' : '')} onClick={() => setShowTheory(!showTheory)}>
              理论带宽
            </button>
          )}
        </div>
      </div>
      <Plot
        label="GPU 多精度 Roofline 性能模型图"
        tall
        options={{
          tooltip: {
            trigger: 'item',
            confine: true,
            backgroundColor: '#172438',
            borderWidth: 0,
            textStyle: { color: '#fff', fontSize: 12 },
            formatter: (p: any) => {
              const d = p.data
              if (d?.phase) {
                return [
                  `<b>${d.phase === 'decode' ? 'Decode' : 'Prefill'}${d.batch ? ` · Batch ${d.batch}` : ''}</b>`,
                  `实测速度 ${fmt(d.tps, ' t/s', 2)}`,
                  `等效算力 ${fmt(d.tflops, ' TFLOP/s', 3)}`,
                  `算术强度 ${fmt(d.intensity, ' FLOP/B', 2)}`,
                  d.effective_bw_gbs ? `等效带宽 ${fmt(d.effective_bw_gbs, ' GB/s', 1)}` : '',
                ].filter(Boolean).join('<br/>')
              }
              const [x, y] = Array.isArray(d) ? d : [0, 0]
              return `<b>${p.seriesName}</b><br/>算术强度 ${fmt(x, ' FLOP/B', 2)}<br/>上限 ${fmt(y, ' TFLOP/s', 2)}`
            },
          },
          xAxis: {
            type: 'log',
            min: minX,
            max: maxX,
            splitLine: gridLine,
            axisLabel: { hideOverlap: true },
            name: '算术强度 (FLOP / Byte)',
            nameLocation: 'middle',
            nameGap: 28,
          },
          yAxis: { type: 'log', min: minY, max: maxY, name: 'TFLOP/s', nameGap: 8, splitLine: gridLine },
          series,
        }}
      />
      <div className="formula-strip row wrap">
        <small>实测显存持续读 {fmt(bw, ' GB/s')}</small>
        {shown.map((c) => (
          <small key={c.precision}>
            {c.precision} {c.rate.toFixed(1)} TFLOP/s（I*={(c.rate * 1000 / bw).toFixed(1)}）
          </small>
        ))}
        <small>主参考拐点 {fmt(primaryRidge, ' FLOP/B')}</small>
      </div>
      {controls}
    </section>
  )
}, (a, b) => a.profile.id === b.profile.id && a.analysis === b.analysis)

export const Microbench = memo(function Microbench({ profile: p, device }: { profile: GpuProfile; device?: GpuDevice }) {
  const [computeView, setComputeView] = useState<'bar' | 'scale'>('bar')
  const [integer, setInteger] = useState(false)
  const peakList = peaks(p)
  const units = [...new Set(p.compute.map((r) => r.unit))]
  const unit = units.length < 2 ? units[0] : integer ? 'TOPS' : 'TFLOP/s'
  const scaleRows = p.compute.filter((r) => r.unit === unit)
  const sizes = [...new Set(scaleRows.map((r) => r.n))].sort((a, b) => a - b)
  const pci = p.pcie
  const bandwidth = [
    ['持续读 Read', 'read_gbs'],
    ['写入 Write', 'write_gbs'],
    ['复制 Copy', 'copy_gbs'],
    ['Triad', 'triad_gbs'],
  ] as const
  const cacheRows = p.cache.filter((r) => r.latency_ns != null || r.read_bw_gbs != null)
  const hasCacheBw = cacheRows.some((r) => r.read_bw_gbs != null)
  const l2Kib = p.device.l2_bytes ? Math.round(p.device.l2_bytes / 1024) : null
  const l2LabelIdx = l2Kib ? cacheRows.findIndex((r) => r.size_kib >= l2Kib) : -1
  const { theoretical_bw_gbs: theory, measured_read_gbs: measured, cache_levels: cl } = p.summary
  const pciTheo = pcieTheory(device?.pcie_max_gen, device?.pcie_max_width)

  return (
    <div className="profiler-two">
      {/* 5. VRAM Bandwidth */}
      <section className="card pad">
        <div className="row space wrap">
          <h2 className="row">显存带宽测试 (VRAM) <MetricHelp id="stream_triad" /></h2>
          <span className="tag">持续读 {fmt(measured, ' GB/s')}</span>
        </div>
        {p.bandwidth.length > 0 ? (
          <Plot
            label="不同数组规模下的显存带宽"
            options={{
              xAxis: { type: 'category', data: p.bandwidth.map((r) => r.size_mib + ' MiB') },
              yAxis: { ...valueAxis, max: theory ? Math.ceil(Math.max(theory, measured || 0) * 1.12 / 20) * 20 : undefined },
              series: bandwidth.map(([name, key], idx) => ({
                ...line,
                name,
                data: p.bandwidth.map((r) => r[key]),
                markLine:
                  idx === 0 && theory
                    ? {
                        silent: true,
                        symbol: 'none',
                        lineStyle: { color: '#94a3b8', type: 'dashed', width: 1.5 },
                        label: { formatter: `理论 ${theory.toFixed(0)} GB/s`, position: 'insideEndTop', color: '#64748b', fontSize: 11 },
                        data: [{ yAxis: theory }],
                      }
                    : undefined,
              })),
            }}
          />
        ) : <p>未取得显存带宽数据。</p>}
        <div className="formula-strip row wrap">
          <small>Read {fmt(p.summary.measured_read_gbs, ' GB/s')}</small>
          <small>Write {fmt(p.summary.measured_write_gbs, ' GB/s')}</small>
          <small>Copy {fmt(p.summary.measured_copy_gbs, ' GB/s')}</small>
          <small>Triad {fmt(p.summary.measured_triad_gbs, ' GB/s')}</small>
          {theory != null && theory > 0 && measured != null && (
            <small>理论达成 {fmt(measured * 100 / theory, '%')}</small>
          )}
        </div>
      </section>

      {/* 6. Multi-Precision Compute (Horizontal Bar + Scale Curve) */}
      <section className="card pad">
        <div className="row space wrap">
          <h2 className="row">GPU 多精度算力测试 <MetricHelp id="multi_precision" /></h2>
          <div className="switch">
            <button aria-pressed={computeView === 'bar'} className={computeView === 'bar' ? 'on' : ''} onClick={() => setComputeView('bar')}>峰值柱状图</button>
            <button aria-pressed={computeView === 'scale'} className={computeView === 'scale' ? 'on' : ''} onClick={() => setComputeView('scale')}>规模曲线</button>
          </div>
        </div>
        {peakList.length ? (
          computeView === 'bar' ? (
            <>
              <Plot
                key="compute-bar"
                label="GPU 多精度算力峰值横向柱状图"
                options={{
                  grid: { left: 10, right: 64, top: 20, bottom: 16, containLabel: true },
                  legend: { show: false },
                  tooltip: {
                    trigger: 'axis',
                    axisPointer: { type: 'shadow' },
                    formatter: (items: any) => {
                      const idx = items[0]?.dataIndex
                      const row = peakList[idx]
                      return row ? `<b>${row.precision}</b><br/>实测峰值 ${row.rate.toFixed(2)} ${row.unit}（N=${row.n}）` : ''
                    },
                  },
                  xAxis: { type: 'value', min: 0, splitLine: gridLine },
                  yAxis: {
                    type: 'category',
                    inverse: true,
                    data: peakList.map((r) => r.precision),
                    axisTick: { show: false },
                    axisLine: { show: false },
                  },
                  series: [
                    {
                      type: 'bar',
                      barMaxWidth: 24,
                      label: {
                        show: true,
                        position: 'right',
                        fontSize: 11,
                        color: '#2c3d55',
                        formatter: (params: any) => {
                          const row = peakList[params.dataIndex]
                          return `${row.rate.toFixed(1)} ${row.unit}`
                        },
                      },
                      data: peakList.map((r) => ({
                        value: r.rate,
                        itemStyle: { color: precColors[r.precision] || '#514bdd', borderRadius: [0, 6, 6, 0] },
                      })),
                    },
                  ],
                }}
              />
              <div className="formula-strip row wrap">
                {peakList.map((r) => (
                  <small key={r.precision}>{r.precision} {r.rate.toFixed(2)} {r.unit}</small>
                ))}
              </div>
            </>
          ) : (
            <>
              <div className="row space wrap">
                <small>矩阵边长 N · {unit}</small>
                {units.length > 1 && (
                  <div className="switch">
                    <button aria-pressed={!integer} className={!integer ? 'on' : ''} onClick={() => setInteger(false)}>浮点</button>
                    <button aria-pressed={integer} className={integer ? 'on' : ''} onClick={() => setInteger(true)}>整数</button>
                  </div>
                )}
              </div>
              <Plot
                key={'scale-' + unit}
                label="各精度随矩阵规模变化的实测算力"
                options={{
                  xAxis: { type: 'category', data: sizes.map(String) },
                  yAxis: valueAxis,
                  series: peakList.filter((r) => r.unit === unit).map(({ precision }) => ({
                    ...line,
                    name: precision,
                    itemStyle: { color: precColors[precision] },
                    lineStyle: { color: precColors[precision], width: 2.3 },
                    data: sizes.map((n) => scaleRows.find((r) => r.n === n && r.precision === precision)?.rate ?? null),
                  })),
                }}
              />
            </>
          )
        ) : <p>未取得矩阵算力测试数据。</p>}
      </section>

      {/* 8. GPU Cache & Memory Hierarchy */}
      <section className="card pad">
        <div className="row space wrap">
          <h2 className="row">GPU 缓存与显存层级 <MetricHelp id="cache_hierarchy" /></h2>
          {l2Kib && <span className="tag">L2 {cacheFmt(p.device.l2_bytes)}</span>}
        </div>
        {cl && (
          <div className="cache-tiers gpu-cache-tiers">
            <div className="cache-tier"><small>Shared Mem</small><strong>{fmt(cl.shared_latency_ns ?? p.summary.shared_latency_ns, ' ns', 1)}</strong><small>单线程延迟</small></div>
            <div className="cache-tier"><small>L1 Cache</small><strong>{fmt(cl.l1?.read_bw_gbs, ' GB/s', 0)}</strong><small>{fmt(cl.l1?.latency_ns, ' ns', 1)}</small></div>
            <div className="cache-tier"><small>L2 Cache</small><strong>{fmt(cl.l2?.read_bw_gbs, ' GB/s', 0)}</strong><small>{fmt(cl.l2?.latency_ns, ' ns', 1)}</small></div>
            <div className="cache-tier"><small>VRAM</small><strong>{fmt(cl.vram?.read_bw_gbs ?? measured, ' GB/s', 0)}</strong><small>{fmt(cl.vram?.latency_ns, ' ns', 1)}</small></div>
          </div>
        )}
        {cacheRows.length ? (
          <Plot
            label="GPU 缓存与显存层级带宽及延迟曲线"
            options={{
              xAxis: { type: 'category', data: cacheRows.map((r) => kibFmt(r.size_kib)), axisLabel: { rotate: 25, fontSize: 11 } },
              yAxis: hasCacheBw
                ? [
                    { ...valueAxis, name: '读带宽 GB/s' },
                    { ...valueAxis, splitLine: { show: false }, name: '延迟 ns' },
                  ]
                : [{ ...valueAxis, name: '延迟 ns' }],
              series: [
                ...(hasCacheBw
                  ? [{
                      ...line,
                      name: '工作集读带宽 (GB/s)',
                      itemStyle: { color: '#008f79' },
                      lineStyle: { color: '#008f79', width: 2.4 },
                      data: cacheRows.map((r) => r.read_bw_gbs ?? null),
                      markLine:
                        l2LabelIdx >= 0
                          ? {
                              silent: true,
                              symbol: 'none',
                              lineStyle: { color: '#d97706', type: 'dashed', width: 1.4 },
                              label: { formatter: `L2 ${cacheFmt(p.device.l2_bytes)}`, color: '#b45309', fontSize: 11 },
                              data: [{ xAxis: kibFmt(cacheRows[l2LabelIdx].size_kib) }],
                            }
                          : undefined,
                    }]
                  : []),
                {
                  ...line,
                  name: '随机指针延迟 (ns)',
                  yAxisIndex: hasCacheBw ? 1 : 0,
                  itemStyle: { color: '#514bdd' },
                  lineStyle: { color: '#514bdd', width: 2.2 },
                  data: cacheRows.map((r) => r.latency_ns),
                },
              ],
            }}
          />
        ) : <p>当前快照没有缓存层级测量结果。</p>}
      </section>

      {/* 10. PCIe & P2P Transfer */}
      <section className="card pad">
        <div className="row space wrap">
          <h2 className="row">PCIe 与卡间传输性能 <MetricHelp id="pcie_transfer" /></h2>
          {device?.pcie_max_gen && device?.pcie_max_width && (
            <span className="tag">{pcie(device.pcie_max_gen, device.pcie_max_width)}{pciTheo ? ` · 理论 ${pciTheo} GB/s` : ''}</span>
          )}
        </div>
        {pci ? (
          <>
            <div className="ceiling-rows">
              <div>
                <span>主机 → GPU (H2D)</span>
                <b>{fmt(pci.h2d_gbs, ' GB/s', 2)}</b>
                <small>延迟 {fmt(pci.h2d_us, ' μs', 1)}{pciTheo && pci.h2d_gbs ? ` · 链路利用 ${(100 * pci.h2d_gbs / pciTheo).toFixed(0)}%` : ''}</small>
              </div>
              <div>
                <span>GPU → 主机 (D2H)</span>
                <b>{fmt(pci.d2h_gbs, ' GB/s', 2)}</b>
                <small>延迟 {fmt(pci.d2h_us, ' μs', 1)}{pciTheo && pci.d2h_gbs ? ` · 链路利用 ${(100 * pci.d2h_gbs / pciTheo).toFixed(0)}%` : ''}</small>
              </div>
              <div>
                <span>双向并发 (Duplex)</span>
                <b>{fmt(pci.bidirectional_gbs, ' GB/s', 2)}</b>
                <small>{measured && pci.h2d_gbs ? `显存带宽约为 PCIe 的 ${(measured / pci.h2d_gbs).toFixed(0)}×` : '双流并发'}</small>
              </div>
            </div>
            {pciTheo && pci.h2d_gbs && (
              <div className="attainment-box">
                <div className="row space">
                  <span>H2D 占 PCIe 理论有效带宽</span>
                  <strong>{fmt(Math.min(100, 100 * pci.h2d_gbs / pciTheo), '%')}</strong>
                </div>
                <div className="bar-track">
                  <div className="bar-fill" style={{ width: Math.min(100, 100 * pci.h2d_gbs / pciTheo) + '%' }} />
                </div>
              </div>
            )}
          </>
        ) : <p>当前快照没有 PCIe 传输测试结果。</p>}
        {p.p2p.length > 0 && (
          <div className="formula-strip row wrap">
            {p.p2p.map((peer) => (
              <small key={peer.peer_index}>P2P · CUDA:{peer.peer_index} {peer.name} · {fmt(peer.gbs, ' GB/s', 2)}</small>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}, (a, b) => a.profile.id === b.profile.id && a.device?.uuid === b.device?.uuid)

/* --------------------------------------------------------------------------
 * Batch Sweep, Concurrency Load, Hybrid Offload & Multi-GPU Charts
 * -------------------------------------------------------------------------- */

export function BatchChart({ run }: { run: GpuRun }) {
  const rows = run.rows.filter((r) => !r.error && r.decode != null)
  if (rows.length < 2) return null
  return (
    <Plot
      label="不同 Batch 大小下的输入与生成吞吐"
      options={{
        grid: { left: 18, right: 18, top: 48, bottom: 10, containLabel: true },
        xAxis: { type: 'category', data: rows.map((r) => `Batch ${r.batch}`) },
        yAxis: [
          { ...valueAxis, name: 'Decode (t/s)' },
          { ...valueAxis, splitLine: { show: false }, name: 'Prefill (t/s)' },
        ],
        series: [
          { ...line, name: 'Decode (t/s)', itemStyle: { color: '#008f79' }, lineStyle: { color: '#008f79', width: 2.5 }, data: rows.map((r) => r.decode) },
          { ...line, name: 'Prefill (t/s)', yAxisIndex: 1, itemStyle: { color: '#514bdd' }, lineStyle: { color: '#514bdd', width: 2.5 }, data: rows.map((r) => r.prefill) },
        ],
      }}
    />
  )
}

export function LoadCharts({ run }: { run: GpuRun }) {
  const rows = run.rows.filter((r) => !r.error && r.decode != null && r.concurrency != null)
  if (!rows.length) return null
  const labels = rows.map((r) => `${r.concurrency} 并发`)
  return (
    <div className="profiler-two">
      <div>
        <Plot
          label="并发数与总吞吐及人均速度关系"
          options={{
            xAxis: { type: 'category', data: labels },
            yAxis: [
              { ...valueAxis, name: '总吞吐 t/s' },
              { ...valueAxis, splitLine: { show: false }, name: '人均 t/s' },
            ],
            series: [
              { type: 'bar', name: '总生成速度 (t/s)', barMaxWidth: 28, itemStyle: { color: '#514bdd', borderRadius: [5, 5, 0, 0] }, data: rows.map((r) => +(r.decode || 0).toFixed(2)) },
              { ...line, name: '单用户平均 (t/s)', yAxisIndex: 1, itemStyle: { color: '#008f79' }, lineStyle: { color: '#008f79', width: 2.4 }, data: rows.map((r) => +(r.decode! / r.concurrency!).toFixed(2)) },
            ],
          }}
        />
      </div>
      <div>
        <Plot
          label="并发数与首 Token 延迟、P95 及显存占用关系"
          options={{
            xAxis: { type: 'category', data: labels },
            yAxis: [
              { ...valueAxis, name: '延迟 ms' },
              { ...valueAxis, splitLine: { show: false }, name: '显存 MiB' },
            ],
            series: [
              { ...line, name: 'TTFT (ms)', itemStyle: { color: '#347bd8' }, lineStyle: { color: '#347bd8', width: 2.2 }, data: rows.map((r) => r.ttft_ms) },
              { ...line, name: 'P95 (ms)', itemStyle: { color: '#d97706' }, lineStyle: { color: '#d97706', width: 2.2 }, data: rows.map((r) => r.p95_ms) },
              { ...line, name: '显存峰值 (MiB)', yAxisIndex: 1, itemStyle: { color: '#9333ea' }, lineStyle: { color: '#9333ea', width: 2, type: 'dashed' }, data: rows.map((r) => r.peak_mib) },
            ],
          }}
        />
      </div>
    </div>
  )
}

export function HybridCharts({ analysis }: { analysis: HybridAnalysis }) {
  const valid = analysis.rows.filter((r) => !r.error && r.decode != null)
  if (!valid.length) return null
  const labels = valid.map((r) =>
    r.offloaded != null && r.total_layers ? `${r.offloaded}/${r.total_layers} 层` : `${r.layers} 层`,
  )
  return (
    <Plot
      label="GPU 卸载层数与生成速度及显存占用曲线"
      options={{
        xAxis: { type: 'category', data: labels },
        yAxis: [
          { ...valueAxis, name: '生成速度 (t/s)' },
          { ...valueAxis, splitLine: { show: false }, name: '显存峰值 (MiB)' },
        ],
        series: [
          {
            ...line,
            name: '生成速度 (t/s)',
            itemStyle: { color: '#008f79' },
            lineStyle: { color: '#008f79', width: 2.8 },
            data: valid.map((r) => r.decode),
          },
          {
            type: 'bar',
            name: '显存峰值 (MiB)',
            yAxisIndex: 1,
            barMaxWidth: 28,
            itemStyle: { color: '#514bdd33', borderColor: '#514bdd', borderWidth: 1.2, borderRadius: [5, 5, 0, 0] },
            data: valid.map((r) => r.peak_mib),
            markLine: analysis.total_vram_mib
              ? {
                  silent: true,
                  symbol: 'none',
                  lineStyle: { color: '#d97706', type: 'dashed', width: 1.5 },
                  label: { formatter: `总显存 ${analysis.total_vram_mib} MiB`, position: 'insideEndTop', color: '#b45309', fontSize: 11 },
                  data: [{ yAxis: analysis.total_vram_mib }],
                }
              : undefined,
          },
        ],
      }}
    />
  )
}
