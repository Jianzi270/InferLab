import { useEffect, useRef, useState } from 'react'
import { init, use, graphic } from 'echarts/core'
import { LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import {
  Activity,
  AlertTriangle,
  Cpu,
  Download,
  FileText,
  Gauge,
  GitCompareArrows,
  Info,
  Layers,
  Play,
  RefreshCw,
  Sparkles,
  Zap,
} from 'lucide-react'
import {
  api,
  cacheFmt,
  date,
  kibFmt,
  modelName,
  paramsFmt,
  size,
  type Capabilities,
  type Experiment,
  type ExperimentDiff,
  type Hardware,
  type HardwareProfile,
  type ProfileAnalysis,
  type ProfileDiff,
  type ProfilerState,
} from './api'
import { MetricHelp } from './MetricDocs'
import { weightSeries } from './quantRoofline'
import { useWeightReferences } from './WeightReferences'

use([
  LineChart,
  ScatterChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkLineComponent,
  SVGRenderer,
])

const SIMD_ORDER = ['SSE4.2', 'AVX', 'AVX2', 'FMA', 'F16C', 'AVX-VNNI', 'AVX-512F', 'AVX-512VNNI', 'AMX']

function fmtNum(v: number | null | undefined, digits = 1, unit = '') {
  return v == null || !Number.isFinite(v) ? '—' : v.toFixed(digits) + unit
}

function exportJSON(filename: string, data: HardwareProfile | ProfileAnalysis) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' })
  const link = document.createElement('a')
  link.href = URL.createObjectURL(blob)
  link.download = filename + '.json'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

function RooflineChart({ analysis }: { analysis: ProfileAnalysis }) {
  const ref = useRef<HTMLDivElement>(null)
  const { roofline } = analysis
  const { visible, controls } = useWeightReferences(
    roofline.bw_ceiling_gbs, roofline.compute_ceiling_gflops, 'GFLOP/s', 'FP32',
  )
  useEffect(() => {
    if (!ref.current || !roofline.curve.length) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    const decodePts = roofline.points
      .filter((p) => p.phase === 'decode')
      .sort((a, b) => a.threads - b.threads)
    const prefillPts = roofline.points
      .filter((p) => p.phase === 'prefill')
      .sort((a, b) => a.threads - b.threads)
    const maxY = Math.max(
      roofline.compute_ceiling_gflops || 100,
      ...roofline.points.map((p) => p.achieved_gflops),
    )
    const minY = Math.min(
      1,
      ...roofline.points.map((p) => p.achieved_gflops).filter((n) => n > 0),
      ...visible.map((r) => r.rate * 0.6),
    )

    chart.setOption({
      animationDuration: 350,
      grid: { left: 60, right: 28, top: 36, bottom: 48 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'item',
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 12,
        textStyle: { color: '#fff', fontSize: 12 },
        formatter: (params: any) => {
          const d = params.data
          if (d?.meta) {
            const m = d.meta
            const label = m.phase === 'decode' ? '文本生成 Decode' : '输入处理 Prefill'
            const regime =
              m.regime === 'memory_bound' ? '带宽侧' : m.regime === 'compute_bound' ? '计算侧' : ''
            return [
              `<b>${label} · ${m.threads} 线程</b>`,
              `实测速度 ${m.tokens_per_s.toFixed(2)} tokens/s`,
              `等效算力 ${m.achieved_gflops.toFixed(1)} GFLOP/s`,
              `有效带宽 ${m.effective_bw_gbs.toFixed(2)} GB/s`,
              `算术强度 ${m.arithmetic_intensity.toFixed(2)} FLOP/B`,
              m.efficiency_pct != null ? `Roofline 利用率 ${m.efficiency_pct.toFixed(1)}%` : '',
              regime ? `区间 · ${regime}` : '',
            ]
              .filter(Boolean)
              .join('<br/>')
          }
          const [x, y] = Array.isArray(d) ? d : [0, 0]
          return `<b>${params.seriesName}</b><br/>算术强度 ${Number(x).toFixed(2)} FLOP/B<br/>吞吐上限 ${Number(y).toFixed(1)} GFLOP/s`
        },
      },
      xAxis: {
        type: 'log',
        name: '算术强度 (FLOP / Byte)',
        nameLocation: 'middle',
        nameGap: 30,
        nameTextStyle: { color: '#5b6b82', fontSize: 12 },
        min: 0.2,
        max: 2048,
        axisLabel: { color: '#68768c', fontSize: 11 },
        splitLine: { lineStyle: { color: '#e9eef4', type: 'dashed' } },
      },
      yAxis: {
        type: 'log',
        name: 'GFLOP/s',
        nameTextStyle: { color: '#5b6b82', fontSize: 12, padding: [0, 0, 4, 0] },
        min: minY,
        max: Math.pow(10, Math.ceil(Math.log10(maxY * 1.4))),
        axisLabel: { color: '#68768c', fontSize: 11 },
        splitLine: { lineStyle: { color: '#e9eef4', type: 'dashed' } },
      },
      series: [
        ...(roofline.theoretical_bw_gbs
          ? [
              {
                name: `理论 DDR 带宽 (${roofline.theoretical_bw_gbs} GB/s)`,
                type: 'line',
                showSymbol: false,
                lineStyle: { color: '#9aa8be', width: 1.5, type: 'dashed' },
                data: roofline.curve
                  .filter((c) => c.theoretical_gflops != null)
                  .map((c) => [c.intensity, c.theoretical_gflops]),
              },
            ]
          : []),
        {
          name: `实测 Roofline (${fmtNum(roofline.bw_ceiling_gbs, 1, ' GB/s')} · ${fmtNum(roofline.compute_ceiling_gflops, 1, ' GFLOP/s')})`,
          type: 'line',
          showSymbol: false,
          lineStyle: { color: '#1b2c47', width: 2.6 },
          areaStyle: {
            color: new graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#514bdd16' },
              { offset: 1, color: '#514bdd02' },
            ]),
          },
          markLine: roofline.ridge_point
            ? {
                silent: true,
                symbol: 'none',
                lineStyle: { color: '#d97706', type: 'dotted', width: 1.6 },
                label: {
                  formatter: `拐点 I* = ${roofline.ridge_point} FLOP/B`,
                  color: '#b45309',
                  backgroundColor: '#ffffffeb',
                  padding: [2, 6],
                  borderRadius: 4,
                  fontSize: 11,
                  position: 'insideStartTop',
                  distance: 8,
                },
                data: [{ xAxis: roofline.ridge_point }],
              }
            : undefined,
          data: roofline.curve.map((c) => [c.intensity, c.measured_gflops]),
        },
        ...weightSeries(visible, minY),
        {
          name: 'Decode 工作点',
          type: 'scatter',
          symbolSize: (_: unknown, p: any) =>
            p.data.meta.threads === analysis.ceiling_comparison.actual_decode_threads ? 15 : 10,
          itemStyle: { color: '#00a58c', borderColor: '#fff', borderWidth: 2 },
          labelLayout: { hideOverlap: true },
          label: {
            show: true,
            position: 'right',
            distance: 7,
            fontSize: 11,
            color: '#047864',
            formatter: (p: any) => p.data.meta.threads + 'T',
          },
          data: decodePts.map((p) => ({
            value: [p.arithmetic_intensity, p.achieved_gflops],
            meta: p,
          })),
        },
        {
          name: 'Prefill 工作点',
          type: 'scatter',
          symbolSize: (_: unknown, p: any) =>
            p.data.meta.threads === analysis.ceiling_comparison.actual_prefill_threads ? 15 : 10,
          itemStyle: { color: '#5856dd', borderColor: '#fff', borderWidth: 2 },
          labelLayout: { moveOverlap: 'shiftY' },
          label: {
            show: true,
            position: 'left',
            distance: 7,
            fontSize: 11,
            color: '#4338ca',
            formatter: (p: any) => p.data.meta.threads + 'T',
          },
          data: prefillPts.map((p) => ({
            value: [p.arithmetic_intensity, p.achieved_gflops],
            meta: p,
          })),
        },
      ],
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [analysis, visible])

  return (
    <>
      <div className="chart tall" role="img" aria-label="Roofline 性能模型图" ref={ref} />
      {controls}
    </>
  )
}

function BandwidthChart({ profile }: { profile: HardwareProfile }) {
  const ref = useRef<HTMLDivElement>(null)
  const sweep = profile.bandwidth?.sweep || []
  const theo = profile.summary.theoretical_bw_gbs
  useEffect(() => {
    if (!ref.current || !sweep.length) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    const maxVal = Math.max(theo || 0, ...sweep.map((s) => Math.max(s.read_gbs, s.copy_gbs, s.triad_gbs)))
    chart.setOption({
      animationDuration: 350,
      grid: { left: 48, right: 20, top: 28, bottom: 34 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'axis',
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 10,
        textStyle: { color: '#fff', fontSize: 12 },
        valueFormatter: (v: number) => (v == null ? '—' : v.toFixed(2) + ' GB/s'),
      },
      xAxis: {
        type: 'category',
        data: sweep.map((s) => (s.threads == null ? '线程数未知' : s.threads + 'T')),
        axisLabel: { color: '#68768c', fontSize: 12 },
        axisLine: { show: false },
        axisTick: { show: false },
      },
      yAxis: {
        type: 'value',
        min: 0,
        max: Math.ceil((maxVal * 1.12) / 10) * 10,
        axisLabel: { color: '#79879b', formatter: '{value}' },
        splitLine: { lineStyle: { color: '#e4e9f0', type: 'dashed' } },
      },
      series: [
        {
          name: '持续读 Read',
          type: 'line',
          symbol: 'circle',
          symbolSize: 8,
          lineStyle: { width: 3, color: '#00a58c' },
          itemStyle: { color: '#00a58c', borderColor: '#fff', borderWidth: 2 },
          areaStyle: {
            color: new graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#00a58c30' },
              { offset: 1, color: '#00a58c02' },
            ]),
          },
          markLine: theo
            ? {
                silent: true,
                symbol: 'none',
                lineStyle: { color: '#94a3b8', type: 'dashed', width: 1.5 },
                label: {
                  formatter: `理论 DDR ${theo} GB/s`,
                  position: 'insideEndTop',
                  color: '#64748b',
                  fontSize: 11,
                },
                data: [{ yAxis: theo }],
              }
            : undefined,
          data: sweep.map((s) => Number(s.read_gbs.toFixed(2))),
        },
        {
          name: 'Triad',
          type: 'line',
          symbol: 'circle',
          symbolSize: 7,
          lineStyle: { width: 2.2, color: '#5856dd' },
          itemStyle: { color: '#5856dd', borderColor: '#fff', borderWidth: 2 },
          data: sweep.map((s) => Number(s.triad_gbs.toFixed(2))),
        },
        {
          name: 'Copy',
          type: 'line',
          symbol: 'circle',
          symbolSize: 6,
          lineStyle: { width: 1.8, color: '#d97706', type: 'dashed' },
          itemStyle: { color: '#d97706' },
          data: sweep.map((s) => Number(s.copy_gbs.toFixed(2))),
        },
      ],
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [profile.id])

  return <div className="chart" role="img" aria-label="内存带宽随线程数变化" ref={ref} />
}

function ScalingChart({ analysis, mode }: { analysis: ProfileAnalysis; mode: 'efficiency' | 'vs_bw' }) {
  const ref = useRef<HTMLDivElement>(null)
  const { scaling } = analysis
  useEffect(() => {
    if (!ref.current || !scaling.rows.length) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    const threads = [...new Set(scaling.rows.map((r) => r.threads))].sort((a, b) => a - b)
    const getRow = (phase: 'prefill' | 'decode', t: number) =>
      scaling.rows.find((r) => r.phase === phase && r.threads === t)

    const pCoreIdx =
      scaling.hybrid && scaling.p_core_physical ? threads.indexOf(scaling.p_core_physical) : -1

    const series: any[] =
      mode === 'efficiency'
        ? [
            {
              name: 'Prefill 并行效率',
              type: 'line',
              symbol: 'circle',
              symbolSize: 8,
              lineStyle: { width: 2.8, color: '#5856dd' },
              itemStyle: { color: '#5856dd', borderColor: '#fff', borderWidth: 2 },
              data: threads.map((t) => getRow('prefill', t)?.parallel_efficiency_pct ?? null),
            },
            {
              name: 'Decode 并行效率',
              type: 'line',
              symbol: 'circle',
              symbolSize: 8,
              lineStyle: { width: 2.8, color: '#00a58c' },
              itemStyle: { color: '#00a58c', borderColor: '#fff', borderWidth: 2 },
              markLine: {
                silent: true,
                symbol: 'none',
                lineStyle: { color: '#94a3b8', type: 'dashed' },
                data: [
                  {
                    yAxis: 100,
                    label: {
                      formatter: '理想 100%',
                      position: 'insideEndTop',
                      color: '#64748b',
                      fontSize: 11,
                    },
                  },
                  ...(pCoreIdx >= 0
                    ? [
                        {
                          xAxis: pCoreIdx,
                          lineStyle: { color: '#d97706', type: 'dotted' },
                          label: {
                            formatter: `${scaling.p_core_physical} 性能核边界`,
                            color: '#b45309',
                            fontSize: 11,
                          },
                        },
                      ]
                    : []),
                ],
              },
              data: threads.map((t) => getRow('decode', t)?.parallel_efficiency_pct ?? null),
            },
          ]
        : [
            {
              name: 'Prefill 加速比',
              type: 'line',
              symbol: 'circle',
              symbolSize: 8,
              lineStyle: { width: 2.8, color: '#5856dd' },
              itemStyle: { color: '#5856dd', borderColor: '#fff', borderWidth: 2 },
              data: threads.map((t) => getRow('prefill', t)?.speedup_vs_1 ?? null),
            },
            {
              name: 'Decode 加速比',
              type: 'line',
              symbol: 'circle',
              symbolSize: 8,
              lineStyle: { width: 2.8, color: '#00a58c' },
              itemStyle: { color: '#00a58c', borderColor: '#fff', borderWidth: 2 },
              data: threads.map((t) => getRow('decode', t)?.speedup_vs_1 ?? null),
            },
            {
              name: 'DRAM 读带宽加速比',
              type: 'line',
              symbol: 'diamond',
              symbolSize: 8,
              lineStyle: { width: 2.2, color: '#d97706', type: 'dashed' },
              itemStyle: { color: '#d97706' },
              data: threads.map((t) => getRow('decode', t)?.bw_speedup_vs_1 ?? null),
            },
          ]

    chart.setOption({
      animationDuration: 350,
      grid: { left: 48, right: 20, top: 28, bottom: 34 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'axis',
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 10,
        textStyle: { color: '#fff', fontSize: 12 },
        valueFormatter: (v: number) =>
          v == null ? '—' : mode === 'efficiency' ? v.toFixed(1) + '%' : v.toFixed(2) + '×',
      },
      xAxis: {
        type: 'category',
        data: threads.map((t) => t + 'T'),
        axisLabel: { color: '#68768c', fontSize: 12 },
        axisLine: { show: false },
        axisTick: { show: false },
      },
      yAxis: {
        type: 'value',
        min: 0,
        axisLabel: {
          color: '#79879b',
          formatter: mode === 'efficiency' ? '{value}%' : '{value}×',
        },
        splitLine: { lineStyle: { color: '#e4e9f0', type: 'dashed' } },
      },
      series,
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [analysis, mode])

  return <div className="chart" role="img" aria-label="多线程扩展效率分析图" ref={ref} />
}

function CacheSweepChart({ profile }: { profile: HardwareProfile }) {
  const ref = useRef<HTMLDivElement>(null)
  const sweep = profile.cache_sweep || []
  const h = profile.summary.cache_hierarchy
  useEffect(() => {
    if (!ref.current || !sweep.length) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    const hasLatency = sweep.some((p) => p.latency_ns != null && p.latency_ns > 0)

    const findNearestIdx = (targetKib: number | null | undefined) => {
      if (!targetKib) return -1
      let best = 0
      let diff = Infinity
      sweep.forEach((p, idx) => {
        const d = Math.abs(Math.log2(p.size_kib) - Math.log2(targetKib))
        if (d < diff) {
          diff = d
          best = idx
        }
      })
      return best
    }

    const markLines: any[] = []
    const l1i = findNearestIdx(h?.l1d_kib)
    const l2i = findNearestIdx(h?.l2_kib)
    const l3i = findNearestIdx(h?.l3_kib)
    if (l1i >= 0 && h?.l1d_kib) {
      markLines.push({
        xAxis: l1i,
        label: { formatter: `L1d ${h.l1d_kib}K`, color: '#475569', fontSize: 11 },
      })
    }
    if (l2i >= 0 && h?.l2_kib) {
      markLines.push({
        xAxis: l2i,
        label: { formatter: `L2 ${kibFmt(h.l2_kib)}`, color: '#475569', fontSize: 11 },
      })
    }
    if (l3i >= 0 && h?.l3_mib) {
      markLines.push({
        xAxis: l3i,
        label: { formatter: `L3 ${h.l3_mib}M`, color: '#475569', fontSize: 11 },
      })
    }

    chart.setOption({
      animationDuration: 350,
      grid: { left: 54, right: hasLatency ? 58 : 24, top: 32, bottom: 40 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'axis',
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 10,
        textStyle: { color: '#fff', fontSize: 12 },
      },
      xAxis: {
        type: 'category',
        data: sweep.map((p) => kibFmt(p.size_kib)),
        axisLabel: { color: '#68768c', fontSize: 11, rotate: 28 },
        axisLine: { show: false },
        axisTick: { show: false },
      },
      yAxis: [
        {
          type: 'value',
          name: '顺序读带宽 (GB/s)',
          nameTextStyle: { color: '#5856dd', fontSize: 11 },
          min: 0,
          axisLabel: { color: '#68768c', fontSize: 11 },
          splitLine: { lineStyle: { color: '#e9eef4', type: 'dashed' } },
        },
        ...(hasLatency
          ? [
              {
                type: 'value',
                name: '随机延迟 (ns)',
                nameTextStyle: { color: '#d97706', fontSize: 11 },
                min: 0,
                axisLabel: { color: '#b45309', fontSize: 11 },
                splitLine: { show: false },
              },
            ]
          : []),
      ],
      series: [
        {
          name: '顺序读带宽 (GB/s)',
          type: 'line',
          yAxisIndex: 0,
          symbol: 'circle',
          symbolSize: 6,
          lineStyle: { width: 2.6, color: '#5856dd' },
          itemStyle: { color: '#5856dd', borderColor: '#fff', borderWidth: 1.5 },
          areaStyle: {
            color: new graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#5856dd30' },
              { offset: 1, color: '#5856dd02' },
            ]),
          },
          markLine: markLines.length
            ? {
                silent: true,
                symbol: 'none',
                lineStyle: { color: '#94a3b8', type: 'dotted', width: 1.4 },
                data: markLines,
              }
            : undefined,
          data: sweep.map((p) => Number(p.read_bw_gbs.toFixed(1))),
        },
        ...(hasLatency
          ? [
              {
                name: '随机指针追踪延迟 (ns)',
                type: 'line',
                yAxisIndex: 1,
                symbol: 'diamond',
                symbolSize: 6,
                lineStyle: { width: 2.3, color: '#d97706' },
                itemStyle: { color: '#d97706', borderColor: '#fff', borderWidth: 1.5 },
                data: sweep.map((p) =>
                  p.latency_ns != null && p.latency_ns > 0 ? Number(p.latency_ns.toFixed(2)) : null,
                ),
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
  }, [profile.id])

  return <div className="chart tall" role="img" aria-label="Cache 层级带宽与延迟扫描图" ref={ref} />
}

// Hide the previous response during the render in which either selection changes.
function useProfileRequest<T>(url: string | null): { data?: T; error?: string } {
  const [response, setResponse] = useState<{ url: string; data?: T; error?: string }>()
  useEffect(() => {
    if (!url) return
    let stale = false
    api<T>(url)
      .then((data) => {
        if (!stale) setResponse({ url, data })
      })
      .catch((e: Error) => {
        if (!stale) setResponse({ url, error: e.message })
      })
    return () => {
      stale = true
    }
  }, [url])
  return response?.url === url ? response : {}
}

export function Profiler({
  experiments,
  initialExpId,
  hardware,
  capabilities,
  benchBusy,
}: {
  experiments: Experiment[]
  initialExpId?: string
  hardware?: Hardware
  capabilities?: Capabilities
  benchBusy: boolean
}) {
  const completed = experiments.filter((e) => e.status === 'completed' && e.summary.length > 0)
  const expId = initialExpId ? completed.find((e) => e.id === initialExpId)?.id : completed[0]?.id
  const [profState, setProfState] = useState<ProfilerState>()
  const [selectedProfileId, setSelectedProfileId] = useState('')
  const [scaleMode, setScaleMode] = useState<'efficiency' | 'vs_bw'>('efficiency')
  const [topic, setTopic] = useState<'roofline' | 'microbench' | 'scaling' | 'arch' | 'all'>('roofline')
  const [error, setError] = useState('')
  const [pollError, setPollError] = useState('')
  const [starting, setStarting] = useState(false)
  const [refresh, setRefresh] = useState(0)

  useEffect(() => {
    let stale = false
    let timer: number
    async function poll() {
      try {
        const data = await api<ProfilerState>('profiler')
        if (stale) return
        setProfState(data)
        setPollError('')
        if (data.status.status === 'running') timer = window.setTimeout(poll, 1000)
      } catch (e) {
        if (stale) return
        setPollError((e as Error).message)
        timer = window.setTimeout(poll, 3000)
      }
    }
    poll()
    return () => {
      stale = true
      window.clearTimeout(timer)
    }
  }, [refresh])

  const running = profState?.status.status === 'running'
  const latest = profState?.latest
  const profileId = selectedProfileId || latest?.id || null
  const isLatest = profileId === latest?.id
  const detail = useProfileRequest<HardwareProfile>(
    profileId && !isLatest ? 'profiler/profiles/' + encodeURIComponent(profileId) : null,
  )
  const profile = isLatest ? latest : detail.data
  const activeProfile = profile?.id === profileId ? profile : undefined
  const query = profileId ? '?profile_id=' + encodeURIComponent(profileId) : ''
  const report = useProfileRequest<ProfileAnalysis>(
    expId && profState && (!profileId || activeProfile?.id === profileId)
      ? 'profiler/analyze/' + encodeURIComponent(expId) + query
      : null,
  )
  const mismatch =
    (profile && !activeProfile) ||
    (report.data && (report.data.experiment_id !== expId || report.data.profile_id !== profileId))
  const analysis = mismatch ? undefined : report.data
  const message = error || pollError || detail.error || report.error

  async function startProfile(mode: 'quick' | 'full') {
    setError('')
    setStarting(true)
    try {
      await api('profiler/run', { mode })
      setSelectedProfileId('')
      setRefresh((n) => n + 1)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setStarting(false)
    }
  }

  const c = analysis?.ceiling_comparison
  const b = analysis?.bottleneck
  const simd = activeProfile ? activeProfile.simd : hardware?.simd
  const topo = activeProfile ? activeProfile.topology : hardware?.topology
  const memory = activeProfile?.environment?.memory_spec
  const fallback = activeProfile?.engine === 'numpy-fallback'
  const sameThreads = c?.decode_ceiling_at_threads_attainment_pct != null
  const attainment = sameThreads
    ? c?.decode_ceiling_at_threads_attainment_pct
    : c?.decode_ceiling_attainment_pct
  const barWidth = attainment != null ? Math.min(100, Math.max(0, attainment)) : 0
  const hasScaling = analysis?.scaling.rows.some((r) => r.threads > 1 && r.speedup_vs_1 != null)
  const hasBwScaling = analysis?.scaling.rows.some((r) => r.threads > 1 && r.bw_speedup_vs_1 != null)
  const hasCost = analysis?.roofline.cost_source !== 'unavailable'
  const cacheSweep = activeProfile?.cache_sweep

  return (
    <>
      <div className="card pad profiler-bar row space wrap">
        <div className="row wrap">
          <div className="row">
            <Activity size={18} className="accent-icon" />
            <b>分析目标实验</b>
          </div>
          {completed.length > 0 ? (
            <select
              className="model-select"
              aria-label="选择要分析的实验"
              value={expId || ''}
              onChange={(e) => {
                window.location.hash = 'profiler/' + encodeURIComponent(e.target.value)
              }}
            >
              {!expId && (
                <option disabled value="">
                  请选择已完成的实验
                </option>
              )}
              {completed.map((e) => (
                <option key={e.id} value={e.id}>
                  {modelName(e.model)} · {e.threads.join('/')}T · {date(e.started)}
                </option>
              ))}
            </select>
          ) : (
            <a className="btn" href="#benchmark/E001">前往基准测试 →</a>
          )}
          {profState && profState.history.length > 1 && (
            <select
              className="model-select"
              aria-label="切换硬件分析快照"
              value={profileId || ''}
              onChange={(e) => setSelectedProfileId(e.target.value === latest?.id ? '' : e.target.value)}
            >
              {profState.history.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.id === latest?.id ? '最新' : '快照'} {date(p.started)} ·{' '}
                  {fmtNum(p.summary.measured_read_gbs, 1, ' GB/s')}
                </option>
              ))}
            </select>
          )}
        </div>
        <div className="row wrap">
          {activeProfile && (
            <button onClick={() => exportJSON(activeProfile.id, activeProfile)}>
              <Download size={15} />
              快照 JSON
            </button>
          )}
          {analysis && (
            <>
              <a
                className="btn"
                download
                href={
                  '/api/profiler/analyze/' +
                  encodeURIComponent(analysis.experiment_id) +
                  '/report?format=html' +
                  (analysis.profile_id ? '&profile_id=' + encodeURIComponent(analysis.profile_id) : '')
                }
              >
                <Download size={15} />
                HTML 报告
              </a>
              <a
                className="btn"
                download
                href={
                  '/api/profiler/analyze/' +
                  encodeURIComponent(analysis.experiment_id) +
                  '/report?format=md' +
                  (analysis.profile_id ? '&profile_id=' + encodeURIComponent(analysis.profile_id) : '')
                }
              >
                <FileText size={15} />
                Markdown
              </a>
              <button
                onClick={() =>
                  exportJSON(`${analysis.experiment_id}-${analysis.profile_id ?? 'analysis'}`, analysis)
                }
              >
                <Download size={15} />
                分析 JSON
              </button>
            </>
          )}
          <button disabled={running || starting || benchBusy} onClick={() => startProfile('quick')}>
            <Zap size={15} />
            快速测算
          </button>
          <button
            className="primary"
            disabled={running || starting || benchBusy}
            onClick={() => startProfile('full')}
          >
            {running || starting ? (
              <RefreshCw size={15} className="spin" />
            ) : (
              <Play size={15} fill="currentColor" />
            )}
            {running ? '微基准测试中…' : activeProfile ? '重测硬件微基准' : '运行硬件微基准'}
          </button>
        </div>
      </div>

      {running && (
        <div className="banner row">
          <RefreshCw size={16} className="spin" />
          正在测量内存带宽、缓存和 FP32 算力。完成后更新快照。
        </div>
      )}
      {activeProfile && (
        <div className="row wrap">
          <span className="tag">{fallback ? 'NumPy 回退测试' : activeProfile.engine}</span>
          <small>
            {activeProfile.environment?.cpu} · {date(activeProfile.started)} ·{' '}
            {fmtNum(activeProfile.duration_s, 1, ' 秒')}
            {' · '}FP32 参考峰值 {fmtNum(activeProfile.summary.peak_compute_gflops, 1, ' GFLOP/s')}
          </small>
        </div>
      )}
      {fallback && (
        <div className="banner">
          当前使用 NumPy 回退探针（安装 g++ 后将自动启用原生 C++/OpenMP 探针）。
          {activeProfile.fallback_reason && <p>原因：{activeProfile.fallback_reason}</p>}
        </div>
      )}
      {profState?.status.status === 'failed' && profState.status.error && (
        <div className="error">硬件微基准执行失败：{profState.status.error}</div>
      )}
      {message && <div className="error">{message}</div>}
      {mismatch && <div className="error">返回的实验或硬件快照与当前选择不符，请重新选择。</div>}
      {expId && !analysis && !message && !mismatch && (
        <div className="banner" role="status">
          正在读取所选实验和硬件快照…
        </div>
      )}
      {initialExpId && !expId && completed.length > 0 && (
        <div className="banner">未找到可分析的指定实验，请从列表中选择。</div>
      )}

      {/* Always-visible 4-KPI Summary Strip */}
      {analysis && c && b && (
        <section className="kpi-strip section-gap" aria-label="CPU 核心性能摘要">
          <div className="kpi-card">
            <small>文本生成 Decode <MetricHelp id="decode" /></small>
            <strong>{fmtNum(c.actual_decode_tps, 2, ' t/s')}</strong>
            <small>{c.actual_decode_threads != null ? `@ ${c.actual_decode_threads} 线程 · 有效 ${fmtNum(c.achieved_decode_bw_gbs, 1, ' GB/s')}` : '—'}</small>
          </div>
          <div className="kpi-card">
            <small>输入处理 Prefill <MetricHelp id="prefill" /></small>
            <strong>{fmtNum(analysis.scaling.rows.filter(r => r.phase === 'prefill').reduce((m, r) => Math.max(m, r.tokens_per_s), 0) || null, 1, ' t/s')}</strong>
            <small>等效算力 {fmtNum(c.achieved_prefill_gflops, 1, ' GFLOP/s')}</small>
          </div>
          <div className="kpi-card">
            <small>估算上限达成率 <MetricHelp id="attainment" /></small>
            <strong>{fmtNum(attainment, 1, '%')}</strong>
            <small>实测读带宽 {fmtNum(c.measured_bw_gbs, 1, ' GB/s')}</small>
          </div>
          <div className="kpi-card accent">
            <small>主瓶颈结论 <MetricHelp id="ridge_point" /></small>
            <strong>{b.primary_label}</strong>
            <small>{modelName(analysis.model.name)} · {analysis.model.quant_type || 'GGUF'}</small>
          </div>
        </section>
      )}

      {/* Hero Row: Bottleneck Diagnosis + Theoretical vs Measured Ceiling */}
      {analysis && c && b ? (
        <section className="profiler-hero section-gap">
          <div className="card pad diag-card">
            <div className="row space wrap">
              <h2 className="row">CPU 性能瓶颈诊断 <MetricHelp id="arithmetic_intensity" /></h2>
              <span className={'tag bottleneck-' + b.primary_code}>{b.primary_label}</span>
            </div>
            <div className="diag-block">
              <div className="row space">
                <b>文本生成 · Decode</b>
                <small>
                  {hasCost
                    ? `算术强度 ${analysis.roofline.decode_intensity} FLOP/B`
                    : '算术强度 —'}
                </small>
              </div>
              <p>{b.decode_diagnosis}</p>
            </div>
            <div className="diag-block">
              <div className="row space">
                <b>输入处理 · Prefill</b>
                <small>
                  {hasCost
                    ? `算术强度 ${analysis.roofline.prefill_intensity} FLOP/B`
                    : '算术强度 —'}
                </small>
              </div>
              <p>{b.prefill_diagnosis}</p>
            </div>
            {b.insights.length > 0 && (
              <div className="insights-list">
                {b.insights.map((ins, i) => (
                  <div key={i} className={'insight-item sev-' + ins.severity}>
                    <div className="row">
                      {ins.severity === 'warn' ? (
                        <AlertTriangle size={15} />
                      ) : ins.severity === 'tip' ? (
                        <Sparkles size={15} />
                      ) : (
                        <Info size={15} />
                      )}
                      <b>{ins.title}</b>
                    </div>
                    <p>{ins.detail}</p>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="card pad ceiling-card">
            <div className="row space">
              <h2 className="row">理论上限 vs 实测性能 <MetricHelp id="attainment" /></h2>
              <Gauge size={19} className="accent-icon" />
            </div>
            <div className="ceiling-rows">
              <div>
                <span>理论内存带宽</span>
                <b>{fmtNum(c.theoretical_bw_gbs, 1, ' GB/s')}</b>
                <small>{c.memory_formula || '缺少内存规格'}</small>
              </div>
              <div>
                <span>实测持续读带宽</span>
                <b>{fmtNum(c.measured_bw_gbs, 2, ' GB/s')}</b>
                <small>
                  {c.measured_bw_gbs == null
                    ? '待运行硬件微基准'
                    : [
                        c.measured_bw_threads == null ? '' : `${c.measured_bw_threads} 线程`,
                        c.bw_vs_theoretical_pct == null ? '' : `理论带宽 ${c.bw_vs_theoretical_pct}%`,
                        c.measured_triad_gbs == null
                          ? ''
                          : `Triad ${fmtNum(c.measured_triad_gbs, 1, ' GB/s')}`,
                      ]
                        .filter(Boolean)
                        .join(' · ')}
                </small>
              </div>
              <div>
                <span>模型活跃权重</span>
                <b>{size(c.active_weight_bytes)}</b>
                <small>
                  {analysis.model.quant_type || 'GGUF'}
                  {analysis.model.active_params
                    ? ` · ${paramsFmt(analysis.model.active_params)} 活跃参数`
                    : ''}
                  {c.bits_per_weight ? ` · ${c.bits_per_weight} bpw` : ''}
                </small>
              </div>
              <div>
                <span>估算生成速度上限</span>
                <b>{fmtNum(c.estimated_decode_ceiling_tps, 1, ' t/s')}</b>
                <small>
                  {c.theoretical_decode_ceiling_tps
                    ? `理论 DDR 上限 ${c.theoretical_decode_ceiling_tps.toFixed(1)} t/s`
                    : '实测读带宽 ÷ 每 token 权重流量'}
                </small>
              </div>
              <div className="highlight-row">
                <span>实际生成速度</span>
                <strong>{fmtNum(c.actual_decode_tps, 2, ' t/s')}</strong>
                <small>
                  {c.actual_decode_threads != null && `${c.actual_decode_threads} 线程 · `}
                  有效带宽 {fmtNum(c.achieved_decode_bw_gbs, 2, ' GB/s')}
                </small>
              </div>
            </div>

            <div className="attainment-box">
              <div className="row space">
                <span>{sameThreads ? '达到同线程估算上限' : '达到估算上限'}</span>
                <strong>{fmtNum(attainment, 1, '%')}</strong>
              </div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: barWidth + '%' }} />
              </div>
              {sameThreads && (
                <small>
                  {c.actual_decode_threads} 线程读带宽{' '}
                  {fmtNum(c.measured_bw_at_best_decode_gbs, 2, ' GB/s')} · 上限{' '}
                  {fmtNum(c.estimated_decode_ceiling_at_threads_tps, 1, ' t/s')}
                </small>
              )}
              <div className="row space wrap">
                <small>{analysis?.workload?.prompt ?? 512} token 输入 {fmtNum(c.prefill_latency_ms, 0, ' ms')}</small>
                <small>等效算力 {fmtNum(c.achieved_prefill_gflops, 1, ' GFLOP/s')}</small>
                {c.prefill_compute_attainment_pct != null && (
                  <small>FP32 峰值 {fmtNum(c.prefill_compute_attainment_pct, 1, '%')}</small>
                )}
              </div>
            </div>
            {c.note && <p className="note">{c.note}</p>}
          </div>
        </section>
      ) : (
        !completed.length && (
          <div className="card empty">
            <Activity size={32} />
            <h3>暂无可分析的 E001 实验</h3>
            <a className="btn" href="#benchmark/E001">前往基准测试 →</a>
          </div>
        )
      )}

      {/* Symmetric 4-Topic Switcher */}
      <div className="topic-bar section-gap" role="tablist" aria-label="CPU 分析专题">
        <div className="topic-pills">
          {([
            ['roofline', '① Roofline 模型'],
            ['microbench', '② 带宽、缓存与算力'],
            ['scaling', '③ 多线程扩展效率'],
            ['arch', '④ 架构、SIMD 与回归'],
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

      {/* Topic 1: Roofline Performance Model */}
      {(topic === 'roofline' || topic === 'all') && analysis && (
        <section className="card pad section-gap">
          <div className="row space wrap">
            <h2 className="row">CPU Roofline 性能模型 <MetricHelp id="ridge_point" /></h2>
            <div className="legend row wrap">
              <span>
                <i style={{ background: '#00a58c' }} />
                Decode 生成
              </span>
              <span>
                <i style={{ background: '#5856dd' }} />
                Prefill 输入
              </span>
            </div>
          </div>
          {analysis.roofline.curve.length > 0 ? (
            <RooflineChart analysis={analysis} />
          ) : (
            <div className="empty">缺少可比较的读带宽或 FP32 算力。请在实验设备上运行硬件微基准。</div>
          )}
          <div className="formula-strip row wrap">
            <small>
              模型数据来源 ·{' '}
              {analysis.roofline.cost_source === 'gguf_header'
                ? 'GGUF 张量信息'
                : hasCost
                  ? '按文件大小估算'
                  : '无法估算'}
              {analysis.model.n_layers ? ` · ${analysis.model.n_layers} 层` : ''}
              {analysis.model.embedding_length ? ` · d=${analysis.model.embedding_length}` : ''}
              {analysis.model.head_count && analysis.model.head_count_kv
                ? ` · ${analysis.model.head_count}Q/${analysis.model.head_count_kv}KV`
                : ''}
            </small>
            <small>
              KV 缓存估算（1K 上下文）· FP16 {fmtNum(analysis.cache_analysis.kv_1k_fp16_mib, 1, ' MiB')} ·
              Q8_0 {fmtNum(analysis.cache_analysis.kv_1k_q8_mib, 1, ' MiB')} · Q4_0{' '}
              {fmtNum(analysis.cache_analysis.kv_1k_q4_mib, 1, ' MiB')}
            </small>
          </div>
        </section>
      )}
      {topic === 'roofline' && !analysis && (
        <div className="card empty section-gap">选择一次已完成的 E001 实验并运行硬件微基准后显示 Roofline 性能模型。</div>
      )}

      {/* Topic 2: Hardware Microbenchmarks (Bandwidth + Cache + FP32 Compute) */}
      {(topic === 'microbench' || topic === 'all') && (
        <>
          <section className="card pad section-gap">
            <div className="row space wrap">
              <div className="row wrap">
                <h2 className="row">内存带宽测试 (DRAM) <MetricHelp id="stream_triad" /></h2>
                {activeProfile?.bandwidth && (
                  <small>{size(activeProfile.bandwidth.array_bytes)} · {activeProfile.bandwidth.isa}</small>
                )}
              </div>
              {activeProfile?.summary.measured_read_gbs != null && (
                <span className="tag completed">
                  {fallback ? '数组求和' : '峰值读'} {activeProfile.summary.measured_read_gbs} GB/s
                </span>
              )}
            </div>
            {fallback && activeProfile?.bandwidth?.sweep.length ? (
              <dl className="compact-dl">
                <dt>数组求和</dt>
                <dd>{fmtNum(activeProfile.bandwidth.sweep[0].read_gbs, 2, ' GB/s')}</dd>
                <dt>复制</dt>
                <dd>{fmtNum(activeProfile.bandwidth.sweep[0].copy_gbs, 2, ' GB/s')}</dd>
                <dt>Triad</dt>
                <dd>{fmtNum(activeProfile.bandwidth.sweep[0].triad_gbs, 2, ' GB/s')}</dd>
              </dl>
            ) : activeProfile?.bandwidth?.sweep.length ? (
              <>
                <div className="legend row">
                  <span>
                    <i style={{ background: '#00a58c' }} />
                    持续读 Read
                  </span>
                  <span>
                    <i style={{ background: '#5856dd' }} />
                    STREAM Triad
                  </span>
                  <span>
                    <i style={{ background: '#d97706' }} />
                    Copy
                  </span>
                  <small>GB/s (10⁹ B/s)</small>
                </div>
                <BandwidthChart profile={activeProfile} />
              </>
            ) : (
              <div className="empty">运行硬件微基准后展示多线程内存带宽曲线。</div>
            )}
          </section>

          <section className="card pad section-gap">
            <div className="row space wrap">
              <div className="row wrap">
                <h2 className="row">Cache 层级性能曲线（L1 / L2 / L3 / DRAM）<MetricHelp id="cache_hierarchy" /></h2>
                {cacheSweep?.length ? (
                  <small>{kibFmt(cacheSweep[0].size_kib)} – {kibFmt(cacheSweep[cacheSweep.length - 1].size_kib)}</small>
                ) : null}
              </div>
              {analysis?.roofline.has_profile && analysis.cache_analysis.model_to_l3_ratio != null && (
                <span className="tag">
                  模型权重 ≈ L3 的 {analysis.cache_analysis.model_to_l3_ratio}×
                  {analysis.cache_analysis.single_layer_mib
                    ? ` · 单层 ${analysis.cache_analysis.single_layer_mib} MiB`
                    : ''}
                </span>
              )}
            </div>
            {activeProfile?.cache_sweep?.length ? (
              <>
                <CacheSweepChart profile={activeProfile} />
                <div className="cache-tiers">
                  {(
                    [
                      [
                        'L1 缓存',
                        'l1',
                        activeProfile.summary.cache_hierarchy?.l1d_kib
                          ? activeProfile.summary.cache_hierarchy.l1d_kib + ' KiB'
                          : '—',
                      ],
                      [
                        'L2 缓存',
                        'l2',
                        activeProfile.summary.cache_hierarchy?.l2_kib
                          ? kibFmt(activeProfile.summary.cache_hierarchy.l2_kib)
                          : '—',
                      ],
                      [
                        'L3 共享缓存',
                        'l3',
                        activeProfile.summary.cache_hierarchy?.l3_mib
                          ? activeProfile.summary.cache_hierarchy.l3_mib + ' MiB'
                          : '—',
                      ],
                      ['主存 DRAM', 'dram', memory ? `${memory.type}-${memory.speed_mts}` : '—'],
                    ] as const
                  ).map(([title, key, cap]) => {
                    const stat = activeProfile.summary.cache_levels?.[key]
                    return (
                      <div key={key} className="cache-tier">
                        <div className="row space">
                          <b>{title}</b>
                          <small>{cap}</small>
                        </div>
                        <div className="tier-nums">
                          <span>{stat ? `${stat.bw_gbs.toFixed(1)} GB/s` : '—'}</span>
                          <small>
                            {stat?.latency_ns != null && stat.latency_ns > 0
                              ? `${stat.latency_ns.toFixed(1)} ns`
                              : ''}
                          </small>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </>
            ) : (
              <div className="empty">运行硬件微基准后生成 L1 / L2 / L3 / DRAM 带宽与延迟扫描曲线。</div>
            )}
          </section>

          {activeProfile?.compute && activeProfile.compute.sweep.filter((p) => p.threads != null).length > 1 && (
            <ComputeScalingCard profile={activeProfile} />
          )}
        </>
      )}

      {/* Topic 3: Multi-Thread Scaling Efficiency */}
      {(topic === 'scaling' || topic === 'all') && (
        <section className="card pad section-gap">
          <div className="row space wrap">
            <h2 className="row">多线程扩展效率与 Amdahl 分析 <MetricHelp id="thread_scaling_amdahl" /></h2>
            <div className="switch">
              <button
                className={scaleMode === 'efficiency' ? 'on' : ''}
                onClick={() => setScaleMode('efficiency')}
              >
                并行效率
              </button>
              <button className={scaleMode === 'vs_bw' ? 'on' : ''} onClick={() => setScaleMode('vs_bw')}>
                带宽对照
              </button>
            </div>
          </div>
          {analysis && hasScaling ? (
            <>
              <div className="legend row">
                <span>
                  <i style={{ background: '#5856dd' }} />
                  Prefill
                </span>
                <span>
                  <i style={{ background: '#00a58c' }} />
                  Decode
                </span>
                {scaleMode === 'vs_bw' && hasBwScaling && (
                  <span>
                    <i style={{ background: '#d97706' }} />
                    DRAM 读带宽
                  </span>
                )}
              </div>
              <ScalingChart analysis={analysis} mode={scaleMode} />
              {scaleMode === 'vs_bw' && !hasBwScaling && (
                <p>没有相同线程数组合的读带宽数据，仅展示推理加速比。</p>
              )}
              <details className="scaling-details" open={topic === 'scaling'}>
                <summary>查看逐线程并行效率、Amdahl 串行比例与同线程带宽上限</summary>
                <div className="scroll">
                  <table className="mini-table">
                    <thead>
                      <tr>
                        <th>阶段</th>
                        <th>线程</th>
                        <th>吞吐 t/s</th>
                        <th>加速比</th>
                        <th>并行效率</th>
                        <th>串行 f</th>
                        <th>同线程读带宽</th>
                        <th>同线程达成率</th>
                      </tr>
                    </thead>
                    <tbody>
                      {analysis.scaling.rows.map((r) => (
                        <tr key={r.phase + '-' + r.threads}>
                          <td>{r.phase === 'decode' ? 'Decode' : 'Prefill'}</td>
                          <td>{r.threads}T</td>
                          <td>{fmtNum(r.tokens_per_s, 2)}</td>
                          <td>{fmtNum(r.speedup_vs_1, 2, '×')}</td>
                          <td>{fmtNum(r.parallel_efficiency_pct, 1, '%')}</td>
                          <td>{fmtNum(r.amdahl_serial_fraction, 3)}</td>
                          <td>{fmtNum(r.bw_at_threads_gbs, 2, ' GB/s')}</td>
                          <td>{fmtNum(r.decode_attainment_at_threads_pct, 1, '%')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            </>
          ) : (
            <div className="empty">请选择同时包含单线程和多线程完整测量的 E001 实验。</div>
          )}
        </section>
      )}

      {/* Topic 4: Architecture, SIMD & Horizontal Regression Diff */}
      {(topic === 'arch' || topic === 'all') && (
        <>
          <section className="profiler-two section-gap">
            <div className="card pad">
              <div className="row space">
                <h2 className="row">
                  <Cpu size={18} />
                  SIMD 指令集与向量化内核
                  <MetricHelp id="simd_isa" />
                </h2>
                {simd && <span className="tag completed">{simd.simd_width_bits}-bit SIMD</span>}
              </div>
              {simd ? (
                <>
                  <div className="simd-grid">
                    {SIMD_ORDER.map((flag) => {
                      const on = Boolean(simd.flags[flag])
                      return (
                        <span key={flag} className={'simd-pill ' + (on ? 'on' : 'off')}>
                          {flag}
                        </span>
                      )
                    })}
                  </div>
                  <dl className="compact-dl">
                    <dt>处理器厂商</dt>
                    <dd>{simd.vendor}</dd>
                    <dt>标称基准频率</dt>
                    <dd>{simd.base_mhz ? `${(simd.base_mhz / 1000).toFixed(2)} GHz` : '—'}</dd>
                    <dt>当前 llama.cpp CPU 内核</dt>
                    <dd>{capabilities?.active_cpu_dll || '未知'}</dd>
                    <dt>当前 GPU 卸载支持</dt>
                    <dd>
                      {capabilities?.gpu_devices.length
                        ? capabilities.gpu_devices.join(', ')
                        : capabilities
                          ? '未检测到可用设备'
                          : '检测中'}
                    </dd>
                  </dl>
                </>
              ) : (
                <p>未检测到 CPUID 指令集信息。</p>
              )}
            </div>

            <div className="card pad">
              <div className="row space">
                <h2 className="row">
                  <Layers size={18} />
                  核心拓扑与各级缓存规格
                </h2>
                {topo?.hybrid && <span className="tag">异构混合架构</span>}
              </div>
              {topo ? (
                <>
                  <div className="topo-pills row wrap">
                    {topo.core_classes.map((cls, i) => (
                      <div key={cls.efficiency_class} className="topo-pill">
                        <b>{topo.hybrid ? (i === 0 ? '性能核 P-Core' : '能效核 E-Core') : '物理核心'}</b>
                        <span>
                          {cls.physical_cores} 核 · {cls.logical_threads} 线程{cls.smt ? ' (SMT)' : ''}
                        </span>
                      </div>
                    ))}
                  </div>
                  <table className="mini-table">
                    <thead>
                      <tr>
                        <th>层级</th>
                        <th>类型</th>
                        <th>单实例容量</th>
                        <th>数量</th>
                        <th>缓存行</th>
                      </tr>
                    </thead>
                    <tbody>
                      {topo.caches.map((c, idx) => (
                        <tr key={idx}>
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
                </>
              ) : (
                <p>未读取到缓存拓扑详情。</p>
              )}
            </div>
          </section>

          <DiffPanel
            profiles={profState?.history || []}
            experiments={completed}
          />
        </>
      )}
    </>
  )
}

function ComputeScalingCard({ profile }: { profile: HardwareProfile }) {
  const ref = useRef<HTMLDivElement>(null)
  const sweep = (profile.compute?.sweep || []).filter((p) => p.threads != null)
  const theo = profile.summary.theoretical_fp32_gflops
  useEffect(() => {
    if (!ref.current || !sweep.length) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    chart.setOption({
      animationDuration: 300,
      grid: { left: 54, right: 20, top: 28, bottom: 32 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'axis',
        confine: true,
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 10,
        textStyle: { color: '#fff', fontSize: 12 },
        valueFormatter: (v: number) => (v == null ? '—' : v.toFixed(1) + ' GFLOP/s'),
      },
      xAxis: {
        type: 'category',
        data: sweep.map((s) => s.threads + 'T'),
        axisLabel: { color: '#68768c', fontSize: 12 },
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
          name: '实测 FP32 FMA 算力',
          type: 'line',
          symbol: 'circle',
          symbolSize: 8,
          lineStyle: { width: 2.8, color: '#514bdd' },
          itemStyle: { color: '#514bdd', borderColor: '#fff', borderWidth: 2 },
          areaStyle: {
            color: new graphic.LinearGradient(0, 0, 0, 1, [
              { offset: 0, color: '#514bdd30' },
              { offset: 1, color: '#514bdd02' },
            ]),
          },
          markLine: theo
            ? {
                silent: true,
                symbol: 'none',
                lineStyle: { color: '#94a3b8', type: 'dashed' },
                label: { formatter: `基频理论参考 ${theo} GFLOP/s`, position: 'insideEndTop', color: '#64748b', fontSize: 11 },
                data: [{ yAxis: theo }],
              }
            : undefined,
          data: sweep.map((s) => Number(s.gflops.toFixed(1))),
        },
      ],
    })
    const obs = new ResizeObserver(() => chart.resize())
    obs.observe(ref.current)
    return () => {
      obs.disconnect()
      chart.dispose()
    }
  }, [profile.id])

  return (
    <section className="card pad section-gap">
      <div className="row space wrap">
        <div className="row wrap">
          <h2 className="row">FP32 FMA 算力多线程扩展 <MetricHelp id="simd_isa" /></h2>
          <small>
            {profile.compute?.isa} · 1T {fmtNum(profile.summary.single_thread_gflops, 1)} → 峰值{' '}
            {fmtNum(profile.summary.peak_compute_gflops, 1, ' GFLOP/s')} @ {profile.summary.peak_compute_threads}T
          </small>
        </div>
        <span className="tag completed">峰值 {fmtNum(profile.summary.peak_compute_gflops, 1, ' GFLOP/s')}</span>
      </div>
      <div className="chart" role="img" aria-label="FP32 算力多线程扩展曲线" ref={ref} />
    </section>
  )
}

function DeltaTag({ pct, invert = false }: { pct: number | null | undefined; invert?: boolean }) {
  if (pct == null || !Number.isFinite(pct)) return <span className="tag">—</span>
  const good = invert ? pct < -1 : pct > 1
  const bad = invert ? pct > 1 : pct < -1
  const cls = good ? 'completed' : bad ? 'failed' : ''
  return (
    <span className={'tag ' + cls}>
      {pct >= 0 ? '+' : ''}
      {pct.toFixed(1)}%
    </span>
  )
}

function DiffPanel({
  profiles,
  experiments,
}: {
  profiles: ProfilerState['history']
  experiments: Experiment[]
}) {
  const canProf = profiles.length >= 2
  const canExp = experiments.length >= 2
  const [kind, setKind] = useState<'profile' | 'experiment'>(canProf ? 'profile' : 'experiment')
  const [pBase, setPBase] = useState(profiles[1]?.id || '')
  const [pTarget, setPTarget] = useState(profiles[0]?.id || '')
  const [eBase, setEBase] = useState(experiments[1]?.id || '')
  const [eTarget, setETarget] = useState(experiments[0]?.id || '')
  const [pDiff, setPDiff] = useState<ProfileDiff | null>(null)
  const [eDiff, setEDiff] = useState<ExperimentDiff | null>(null)

  useEffect(() => {
    if (!pBase && profiles[1]) setPBase(profiles[1].id)
    if (!pTarget && profiles[0]) setPTarget(profiles[0].id)
  }, [profiles.length])

  useEffect(() => {
    if (!eBase && experiments[1]) setEBase(experiments[1].id)
    if (!eTarget && experiments[0]) setETarget(experiments[0].id)
  }, [experiments.length])

  useEffect(() => {
    if (kind !== 'profile' || !pBase || !pTarget || pBase === pTarget) {
      setPDiff(null)
      return
    }
    api<ProfileDiff>(
      `profiler/compare?base_id=${encodeURIComponent(pBase)}&target_id=${encodeURIComponent(pTarget)}`,
    )
      .then(setPDiff)
      .catch(() => setPDiff(null))
  }, [kind, pBase, pTarget])

  useEffect(() => {
    if (kind !== 'experiment' || !eBase || !eTarget || eBase === eTarget) {
      setEDiff(null)
      return
    }
    api<ExperimentDiff>(
      `experiments/compare?base_id=${encodeURIComponent(eBase)}&target_id=${encodeURIComponent(eTarget)}`,
    )
      .then(setEDiff)
      .catch(() => setEDiff(null))
  }, [kind, eBase, eTarget])

  if (!canProf && !canExp) return null

  return (
    <section className="card pad section-gap">
      <div className="row space wrap">
        <h2 className="row">
          <GitCompareArrows size={18} className="accent-icon" />
          横向对比与回归分析
        </h2>
        <div className="switch">
          <button
            disabled={!canProf}
            className={kind === 'profile' ? 'on' : ''}
            onClick={() => setKind('profile')}
          >
            硬件微基准对比
          </button>
          <button
            disabled={!canExp}
            className={kind === 'experiment' ? 'on' : ''}
            onClick={() => setKind('experiment')}
          >
            实验回归对比
          </button>
        </div>
      </div>

      {kind === 'profile' && canProf && (
        <>
          <div className="row wrap diff-pickers">
            <select aria-label="基准硬件快照" value={pBase} onChange={(e) => setPBase(e.target.value)}>
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  基准 · {date(p.started)} · {fmtNum(p.summary.measured_read_gbs, 1, ' GB/s')}
                </option>
              ))}
            </select>
            <span>→</span>
            <select aria-label="目标硬件快照" value={pTarget} onChange={(e) => setPTarget(e.target.value)}>
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  对比 · {date(p.started)} · {fmtNum(p.summary.measured_read_gbs, 1, ' GB/s')}
                </option>
              ))}
            </select>
          </div>
          {pDiff && (
            <>
              {pDiff.environment_changes.length > 0 && (
                <div className="insight-item sev-warn" style={{ marginTop: 12 }}>
                  <b>环境条件变化</b>
                  <p>
                    {pDiff.environment_changes
                      .map((c) => `${c.field}：${String(c.base ?? '—')} → ${String(c.target ?? '—')}`)
                      .join('；')}
                  </p>
                </div>
              )}
              <div className="scroll">
                <table className="mini-table">
                  <thead>
                    <tr>
                      <th>指标</th>
                      <th>基准</th>
                      <th>对比</th>
                      <th>变化</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(
                      [
                        ['持续读带宽 (GB/s)', 'measured_read_gbs'],
                        ['STREAM Triad (GB/s)', 'measured_triad_gbs'],
                        ['FP32 FMA 峰值 (GFLOP/s)', 'peak_compute_gflops'],
                        ['单核 FP32 (GFLOP/s)', 'single_thread_gflops'],
                      ] as const
                    ).map(([label, key]) => {
                      const m = pDiff.metrics[key]
                      return (
                        <tr key={key}>
                          <td>{label}</td>
                          <td>{fmtNum(m?.base, 2)}</td>
                          <td>
                            <b>{fmtNum(m?.target, 2)}</b>
                          </td>
                          <td>
                            <DeltaTag pct={m?.delta_pct} />
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </>
      )}

      {kind === 'experiment' && canExp && (
        <>
          <div className="row wrap diff-pickers">
            <select aria-label="基准实验" value={eBase} onChange={(e) => setEBase(e.target.value)}>
              {experiments.map((e) => (
                <option key={e.id} value={e.id}>
                  基准 · {modelName(e.model)} · {date(e.started)}
                </option>
              ))}
            </select>
            <span>→</span>
            <select aria-label="对比实验" value={eTarget} onChange={(e) => setETarget(e.target.value)}>
              {experiments.map((e) => (
                <option key={e.id} value={e.id}>
                  对比 · {modelName(e.model)} · {date(e.started)}
                </option>
              ))}
            </select>
          </div>
          {eDiff && (
            <>
              {eDiff.condition_diffs.length > 0 && (
                <div className="insight-item sev-warn" style={{ marginTop: 12 }}>
                  <b>测试条件差异</b>
                  <p>
                    {eDiff.condition_diffs
                      .map((c) => `${c.field}：${String(c.base ?? '—')} → ${String(c.target ?? '—')}`)
                      .join('；')}
                  </p>
                </div>
              )}
              <div className="scroll">
                <table className="mini-table">
                  <thead>
                    <tr>
                      <th>线程</th>
                      <th>Prefill 基准</th>
                      <th>Prefill 对比</th>
                      <th>Prefill 变化</th>
                      <th>Decode 基准</th>
                      <th>Decode 对比</th>
                      <th>Decode 变化</th>
                    </tr>
                  </thead>
                  <tbody>
                    {eDiff.by_threads.map((r) => (
                      <tr key={r.threads}>
                        <td>{r.threads}T</td>
                        <td>{fmtNum(r.base_prefill_tps, 2)}</td>
                        <td>{fmtNum(r.target_prefill_tps, 2)}</td>
                        <td>
                          <DeltaTag pct={r.prefill_delta_pct} />
                        </td>
                        <td>{fmtNum(r.base_decode_tps, 2)}</td>
                        <td>
                          <b>{fmtNum(r.target_decode_tps, 2)}</b>
                        </td>
                        <td>
                          <DeltaTag pct={r.decode_delta_pct} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </>
      )}
    </section>
  )
}
