import { useEffect, useState } from 'react'
import { ArrowRight, CircuitBoard, Cpu, Layers, Zap } from 'lucide-react'
import { api, modelName, type Experiment, type Hardware, type ProfilerState } from './api'
import { fmt } from './GpuCharts'
import type { GpuRun, GpuState } from './gpuApi'
import { MetricHelp } from './MetricDocs'

type Props = {
  hardware?: Hardware
  experiments: Experiment[]
  gpu?: GpuState
}

function bestRow(run?: GpuRun) {
  return run?.rows.filter((r) => !r.error && r.decode != null).sort((a, b) => b.decode! - a.decode!)[0]
}

function bestCpuPhase(exp: Experiment | undefined, phase: 'decode' | 'prefill'): number | null {
  if (!exp?.summary?.length) return null
  const rows = exp.summary.filter((s) => s.phase === phase && s.median_tokens_per_s > 0)
  return rows.length ? Math.max(...rows.map((s) => s.median_tokens_per_s)) : null
}

function RatioBar({ label, value, max, unit, color, sub }: {
  label: string
  value: number | null | undefined
  max: number
  unit: string
  color: string
  sub?: string
}) {
  const pct = value != null && max > 0 ? Math.min(100, Math.max(3, (value / max) * 100)) : 0
  return (
    <div className="ratio-row">
      <div className="row space">
        <span className="ratio-label">{label}</span>
        <b>{value != null ? `${value.toFixed(1)} ${unit}` : '未测'}</b>
      </div>
      <div className="ratio-track">
        {value != null && <div className="ratio-fill" style={{ width: pct + '%', background: color }} />}
      </div>
      {sub && <small>{sub}</small>}
    </div>
  )
}

export function AnalysisOverview({ hardware, experiments, gpu }: Props) {
  const [cpuProf, setCpuProf] = useState<ProfilerState>()

  useEffect(() => {
    let active = true
    api<ProfilerState>('profiler').then((d) => { if (active) setCpuProf(d) }).catch(() => {})
    return () => { active = false }
  }, [])

  const cpuExp = experiments.find((e) => e.status === 'completed')
  const cpuDecode = bestCpuPhase(cpuExp, 'decode')
  const cpuPrefill = bestCpuPhase(cpuExp, 'prefill')
  const cpuSnap = cpuProf?.latest
  const cpuBw = cpuSnap?.summary.measured_read_gbs ?? null
  const cpuTheoBw = cpuSnap?.summary.theoretical_bw_gbs ?? hardware?.memory_spec?.theoretical_bandwidth_gbs ?? null
  const cpuFp32Tflops = cpuSnap?.summary.peak_compute_gflops != null ? cpuSnap.summary.peak_compute_gflops / 1000 : null

  const gpuDev = gpu?.devices[0]
  const gpuSnap = gpu?.profiles[0]
  const gpuBw = gpuSnap?.summary.measured_read_gbs ?? null
  const gpuTheoBw = gpuSnap?.summary.theoretical_bw_gbs ?? gpuDev?.theoretical_bw_gbs ?? null
  const pcieBw = gpuSnap?.pcie?.h2d_gbs ?? gpuSnap?.pcie?.d2h_gbs ?? null
  const gpuFp32 = gpuSnap?.summary.peak_fp32_tflops ?? null
  const gpuFp16 = gpuSnap?.summary.peak_fp16_tflops ?? null

  const gpuSingle = gpu?.runs.find((r) => r.kind === 'single' || r.kind === 'standard')
  const gpuHybrid = gpu?.runs.find((r) => r.kind === 'hybrid')
  const gpuLoad = gpu?.runs.find((r) => r.kind === 'load')
  const gpuBest = bestRow(gpuSingle)
  const hybridBest = bestRow(gpuHybrid)
  const loadBest = bestRow(gpuLoad)

  const bwMax = Math.max(gpuBw || 0, cpuBw || 0, pcieBw || 0, 1)
  const computeMax = Math.max(gpuFp16 || 0, gpuFp32 || 0, cpuFp32Tflops || 0, 0.1)
  const decodeMax = Math.max(gpuBest?.decode || 0, hybridBest?.decode || 0, cpuDecode || 0, 1)

  const bwRatio = gpuBw && cpuBw ? gpuBw / cpuBw : null
  const pcieRatio = gpuBw && pcieBw ? gpuBw / pcieBw : null
  const decodeRatio = gpuBest?.decode && cpuDecode ? gpuBest.decode / cpuDecode : null

  return (
    <div className="overview-stack">
      {/* Unified Hardware & Speed Bridge */}
      <section className="card pad">
        <div className="row space wrap">
          <h2 className="row">
            <Zap size={18} className="accent-icon" />
            CPU ↔ GPU ↔ PCIe 能力对照
            <MetricHelp id="theoretical_vs_measured_bw" label="CPU/GPU/PCIe 带宽对照" />
          </h2>
        </div>

        <div className="bridge-grid section-gap">
          <div className="bridge-card">
            <div className="row space">
              <h3>存储与总线带宽</h3>
              {bwRatio != null && <span className="tag completed">显存 ≈ 内存 {bwRatio.toFixed(1)}×</span>}
            </div>
            <RatioBar
              label="GPU 显存持续读"
              value={gpuBw}
              max={bwMax}
              unit="GB/s"
              color="#00a58c"
              sub={gpuTheoBw ? `理论 ${gpuTheoBw.toFixed(0)} GB/s${gpuBw ? ` · ${(100 * gpuBw / gpuTheoBw).toFixed(0)}%` : ''}` : undefined}
            />
            <RatioBar
              label="CPU 内存持续读"
              value={cpuBw}
              max={bwMax}
              unit="GB/s"
              color="#514bdd"
              sub={cpuTheoBw ? `理论 ${cpuTheoBw.toFixed(0)} GB/s${cpuBw ? ` · ${(100 * cpuBw / cpuTheoBw).toFixed(0)}%` : ''}` : undefined}
            />
            <RatioBar
              label="PCIe 主机 ↔ GPU"
              value={pcieBw}
              max={bwMax}
              unit="GB/s"
              color="#d97706"
              sub={pcieRatio ? `显存 / PCIe ≈ ${pcieRatio.toFixed(0)}×` : undefined}
            />
          </div>

          <div className="bridge-card">
            <div className="row space">
              <h3>矩阵计算算力</h3>
              {gpuFp16 && cpuFp32Tflops ? (
                <span className="tag completed">GPU FP16 ≈ CPU {(gpuFp16 / cpuFp32Tflops).toFixed(0)}×</span>
              ) : null}
            </div>
            <RatioBar
              label="GPU FP16 (Tensor Core)"
              value={gpuFp16}
              max={computeMax}
              unit="TFLOP/s"
              color="#00a58c"
              sub={gpuSnap?.summary.peak_int8_tops ? `INT8 ${gpuSnap.summary.peak_int8_tops.toFixed(1)} TOPS` : undefined}
            />
            <RatioBar
              label="GPU FP32 (CUDA Core)"
              value={gpuFp32}
              max={computeMax}
              unit="TFLOP/s"
              color="#347bd8"
              sub={gpuSnap?.summary.peak_tf32_tflops ? `TF32 ${gpuSnap.summary.peak_tf32_tflops.toFixed(1)} TFLOP/s` : undefined}
            />
            <RatioBar
              label="CPU FP32 FMA"
              value={cpuFp32Tflops}
              max={computeMax}
              unit="TFLOP/s"
              color="#514bdd"
              sub={cpuSnap?.summary.peak_compute_gflops ? `${cpuSnap.summary.peak_compute_gflops.toFixed(0)} GFLOP/s @ ${cpuSnap.summary.peak_compute_threads || '—'}T` : undefined}
            />
          </div>

          <div className="bridge-card">
            <div className="row space">
              <h3>实测生成速度 (Decode)</h3>
              {decodeRatio != null && <span className="tag completed">GPU 提速 {decodeRatio.toFixed(1)}×</span>}
            </div>
            <RatioBar
              label="GPU 全层卸载"
              value={gpuBest?.decode}
              max={decodeMax}
              unit="t/s"
              color="#00a58c"
              sub={gpuSingle ? `${modelName(gpuSingle.model)} · Prefill ${fmt(gpuBest?.prefill, ' t/s', 0)}` : undefined}
            />
            <RatioBar
              label="混合推理最优"
              value={hybridBest?.decode}
              max={decodeMax}
              unit="t/s"
              color="#d97706"
              sub={gpuHybrid && hybridBest ? `${hybridBest.offloaded ?? hybridBest.layers} 层 · 显存 ${fmt(hybridBest.peak_mib, ' MiB', 0)}` : undefined}
            />
            <RatioBar
              label="CPU 纯内存推理"
              value={cpuDecode}
              max={decodeMax}
              unit="t/s"
              color="#514bdd"
              sub={cpuExp ? `${modelName(cpuExp.model)} · Prefill ${fmt(cpuPrefill, ' t/s', 0)}` : undefined}
            />
          </div>
        </div>
      </section>

      {/* Symmetric Entry Cards: CPU vs GPU vs Hybrid */}
      <div className="overview-cards">
        <section className="card pad overview-pillar">
          <div className="row space">
            <h3 className="row"><Cpu size={18} className="accent-icon" />CPU 分析</h3>
            <span className="tag scope-CPU">{hardware?.physical_cores || '—'}C / {hardware?.logical_threads || '—'}T</span>
          </div>
          <p className="pillar-name">{hardware?.cpu || '检测中…'}</p>
          <div className="pillar-stats">
            <div><small>最新 Decode</small><strong>{fmt(cpuDecode, ' t/s', 1)}</strong></div>
            <div><small>内存持续读</small><strong>{fmt(cpuBw, ' GB/s', 1)}</strong></div>
            <div><small>FP32 峰值</small><strong>{fmt(cpuSnap?.summary.peak_compute_gflops, ' GF/s', 0)}</strong></div>
          </div>
          <a className="btn primary" href="#profiler/cpu">进入 CPU 分析 <ArrowRight size={15} /></a>
        </section>

        <section className="card pad overview-pillar">
          <div className="row space">
            <h3 className="row"><CircuitBoard size={18} className="accent-icon" />GPU 分析</h3>
            <span className="tag scope-GPU">
              {gpuDev ? `${(gpuDev.memory_total_mib! / 1024).toFixed(0)} GiB` : '未检测到'}
            </span>
          </div>
          <p className="pillar-name">{gpuDev?.name || hardware?.gpus[0]?.name || '未检测到 NVIDIA GPU'}</p>
          <div className="pillar-stats">
            <div><small>最新 Decode</small><strong>{fmt(gpuBest?.decode, ' t/s', 1)}</strong></div>
            <div><small>显存持续读</small><strong>{fmt(gpuBw, ' GB/s', 1)}</strong></div>
            <div><small>多并发峰值</small><strong>{fmt(loadBest?.decode, ' t/s', 1)}</strong></div>
          </div>
          <a className="btn primary" href="#profiler/gpu">进入 GPU 分析 <ArrowRight size={15} /></a>
        </section>

        <section className="card pad overview-pillar">
          <div className="row space">
            <h3 className="row"><Layers size={18} className="accent-icon" />混合推理 & 多卡</h3>
            <span className="tag scope-混合">CPU + GPU</span>
          </div>
          <p className="pillar-name">
            {gpuDev?.pcie_max_gen && gpuDev?.pcie_max_width
              ? `PCIe Gen ${gpuDev.pcie_max_gen} × ${gpuDev.pcie_max_width} · ${gpu?.devices.length ?? 0} 张显卡`
              : `${gpu?.devices.length ?? 0} 张显卡`}
          </p>
          <div className="pillar-stats">
            <div><small>混合最优速度</small><strong>{fmt(hybridBest?.decode, ' t/s', 1)}</strong></div>
            <div><small>PCIe H2D</small><strong>{fmt(pcieBw, ' GB/s', 1)}</strong></div>
            <div><small>多卡设备数</small><strong>{gpu?.devices.length ?? 0} 张</strong></div>
          </div>
          <div className="row wrap">
            <a className="btn" href="#profiler/hybrid">混合推理 <ArrowRight size={14} /></a>
            <a className="btn" href="#profiler/multi">多卡分析 <ArrowRight size={14} /></a>
          </div>
        </section>
      </div>
    </div>
  )
}
