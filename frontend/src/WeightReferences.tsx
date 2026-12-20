import { useMemo, useState } from 'react'
import { weightReferences } from './quantRoofline'
import './weight-references.css'

export function useWeightReferences(
  bandwidth: number | null,
  peak: number | null,
  unit: 'GFLOP/s' | 'TFLOP/s',
  precision: string,
) {
  const [hidden, setHidden] = useState<string[]>([])
  const rows = useMemo(() => weightReferences(bandwidth, peak, unit), [bandwidth, peak, unit])
  const visible = useMemo(() => rows.filter((r) => !hidden.includes(r.name)), [rows, hidden])

  const controls = rows.length > 0 && (
    <div className="weight-references" role="group" aria-label="权重格式参考线">
      <b>单 token 生成 · 权重格式参考</b>
      <div className="weight-switches">
        {rows.map(({ name, color, intensity, rateLabel }) => {
          const on = !hidden.includes(name)
          return (
            <button
              type="button"
              key={name}
              aria-pressed={on}
              style={on ? { borderColor: color, color } : undefined}
              onClick={() => setHidden(on ? [...hidden, name] : hidden.filter((x) => x !== name))}
            >
              <b><span aria-hidden="true">{on ? '◆' : '◇'}</span> {name}</b>
              <span>{intensity.toFixed(2)} FLOP/B</span>
              <span>{rateLabel}</span>
            </button>
          )
        })}
      </div>
      <small>
        竖虚线表示权重的算术强度（横轴），横线表示实测算力上限（纵轴）。暂无低比特内核的实测峰值，菱形为估算值。每个权重按读取一次、计算 2 FLOP 估算，取实测读带宽 × 算术强度与 {precision} 峰值中的较小值。
        量化块含缩放参数，未计入 KV、激活和解量化开销。
      </small>
    </div>
  )
  return { visible, controls }
}
