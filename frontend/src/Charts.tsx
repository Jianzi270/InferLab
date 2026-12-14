import { useEffect, useRef, useState } from 'react'
import { init, use, graphic } from 'echarts/core'
import { LineChart } from 'echarts/charts'
import { GridComponent, TooltipComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import { ArrowUpRight, ChartNoAxesCombined, Lightbulb, MemoryStick } from 'lucide-react'
import { best, labels, phases, speed, type Experiment } from './api'

use([LineChart, GridComponent, TooltipComponent, SVGRenderer])
const colors = ['#5856dd', '#00a58c']

export function Performance({ exp, open }: { exp: Experiment; open?: () => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const [relative, setRelative] = useState(false)
  const ratio = relative && exp.summary.some((s) => s.speedup_vs_1 != null)
  useEffect(() => {
    if (!ref.current) return
    const chart = init(ref.current, undefined, { renderer: 'svg' })
    const threads = [...new Set(exp.summary.map((s) => s.threads))].sort((a, b) => a - b)
    const unit = ratio ? '×' : ' t/s'
    chart.setOption({
      animationDuration: 350,
      grid: { left: 44, right: 22, top: 25, bottom: 34 },
      textStyle: { fontFamily: 'Segoe UI, Microsoft YaHei, sans-serif' },
      tooltip: {
        trigger: 'axis',
        confine: true,
        renderMode: 'richText',
        backgroundColor: '#172438',
        borderWidth: 0,
        padding: 12,
        textStyle: { color: '#fff', fontSize: 13 },
        axisPointer: { lineStyle: { color: '#98a2b7', type: 'dashed' } },
        valueFormatter: (v: number) => (v == null ? '—' : v.toFixed(2) + unit),
      },
      xAxis: {
        type: 'category',
        boundaryGap: threads.length < 2,
        data: threads.map((t) => t + ' 线程'),
        axisLabel: { color: '#68768c', fontSize: 12, margin: 14 },
        axisLine: { show: false },
        axisTick: { show: false },
      },
      yAxis: {
        type: 'value',
        min: 0,
        splitNumber: 4,
        axisLabel: { color: '#79879b', formatter: ratio ? '{value}×' : '{value}' },
        splitLine: { lineStyle: { color: '#e4e9f0', type: 'dashed' } },
      },
      series: phases.map((phase, i) => ({
        name: labels[phase],
        type: 'line',
        smooth: false,
        symbol: 'circle',
        symbolSize: 9,
        lineStyle: { width: 3, color: colors[i] },
        itemStyle: { color: colors[i], borderColor: '#fff', borderWidth: 2 },
        areaStyle: {
          color: new graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: colors[i] + '38' },
            { offset: 1, color: colors[i] + '01' },
          ]),
        },
        data: threads.map((t) => {
          const row = exp.summary.find((s) => s.phase === phase && s.threads === t)
          return (ratio ? row?.speedup_vs_1 : row?.median_tokens_per_s) ?? null
        }),
      })),
    })
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(ref.current)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [exp.id, exp.status, exp.summary.length, ratio])
  const winners = phases.map((p) => best(exp, p))
  const same = winners[0] && winners[0].threads === winners[1]?.threads
  return (
    <section className="performance">
      <div className="card plot">
        <div className="row space">
          <h2>线程扩展性能</h2>
          <div className="switch">
            <button className={!ratio ? 'on' : ''} onClick={() => setRelative(false)}>
              吞吐量
            </button>
            <button
              disabled={!exp.summary.some((s) => s.speedup_vs_1 != null)}
              title="需要完整的单线程基准"
              className={ratio ? 'on' : ''}
              onClick={() => setRelative(true)}
            >
              加速比
            </button>
          </div>
        </div>
        <div className="legend row">
          <span>
            <i />
            输入处理 Prefill
          </span>
          <span>
            <i />
            文本生成 Decode
          </span>
          <small>{ratio ? '相对单线程' : 'tokens/s'}</small>
        </div>
        <div className="chart" role="img" aria-label="各线程数的输入处理和文本生成性能" ref={ref} />
      </div>
      <div className="card score">
        <div className="row space">
          <h2>{exp.status === 'completed' ? '最佳实测表现' : '已完成样本'}</h2>
          {open ? (
            <button className="icon" aria-label="打开实验报告" onClick={open}>
              <ArrowUpRight size={19} />
            </button>
          ) : (
            <ChartNoAxesCombined size={19} />
          )}
        </div>
        {phases.map((p, i) => (
          <div key={p} className={'speed s' + i}>
            <div className="row space">
              <span>
                <i />
                {labels[p]}
              </span>
              {winners[i] && <small>{winners[i]?.threads} 线程</small>}
            </div>
            <strong>{speed(winners[i])}</strong> <small>tokens/s</small>
          </div>
        ))}
        <div className="peak row space">
          <span className="row">
            <MemoryStick size={17} />
            峰值内存
          </span>
          <b>{exp.peak_mib ? exp.peak_mib.toFixed(1) + ' MiB' : '—'}</b>
        </div>
        <div className="insight row">
          <Lightbulb size={16} />
          {exp.status !== 'completed'
            ? '未完成的实验不参与排名'
            : exp.repeats === 1
              ? '每组仅测 1 次，建议复测'
              : same
                ? exp.threads.length > 1
                  ? '两项速度均在 ' + winners[0]?.threads + ' 线程时最高'
                  : '仅测试了 ' + winners[0]?.threads + ' 线程'
                : '两个阶段的最佳线程数不同'}
        </div>
      </div>
    </section>
  )
}
