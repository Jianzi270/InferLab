import type { LineSeriesOption } from 'echarts/charts'

// GGML block sizes include scales and other per-block storage (backend/gguf.py).
const formats = [
  { name: 'FP32', weights: 1, bytes: 4, color: '#374765' },
  { name: 'FP16', weights: 1, bytes: 2, color: '#008273' },
  { name: 'Q8_0', weights: 32, bytes: 34, color: '#1469bc' },
  { name: 'Q4_0', weights: 32, bytes: 18, color: '#9227b0' },
  { name: 'Q3_K', weights: 256, bytes: 110, color: '#be4317' },
]

export function weightReferences(bwGBs: number | null, peak: number | null, unit: 'GFLOP/s' | 'TFLOP/s') {
  if (!bwGBs || bwGBs <= 0 || !peak || peak <= 0) return []
  return formats.map(({ name, weights, bytes, color }) => {
    // Single-token matrix-vector product: one multiply-add per streamed weight.
    const intensity = 2 * weights / bytes
    const rate = Math.min(peak, bwGBs * intensity / (unit === 'TFLOP/s' ? 1000 : 1))
    return {
      name, color, intensity, rate,
      bpw: bytes * 8 / weights,
      rateLabel: rate.toFixed(unit === 'TFLOP/s' ? 3 : 1) + ' ' + unit,
    }
  })
}

export function weightSeries(rows: ReturnType<typeof weightReferences>, minY: number): LineSeriesOption[] {
  return rows.map(({ name, color, intensity, rate, bpw, rateLabel }) => ({
    id: 'weight-' + name,
    type: 'line',
    animation: false,
    symbol: 'diamond',
    symbolSize: 10,
    lineStyle: { color, width: 1.5, type: 'dashed', opacity: 0.7 },
    itemStyle: { color, borderWidth: 1, borderColor: '#fff' },
    tooltip: {
      formatter: `<b>${name} 权重参考</b><br/>${bpw} bit/权重<br/>算术强度 ${intensity.toFixed(2)} FLOP/B<br/>估算上限 ${rateLabel}`,
    },
    data: [
      { value: [intensity, minY], symbol: 'none' },
      [intensity, rate],
    ],
  }))
}
