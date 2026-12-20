import assert from 'node:assert/strict'
import test from 'node:test'
import { changes, changePercent, comparisonRun, initialPoints, overlaps } from '../src/comparisonData.ts'

const config = { prompt: 512, generation: 128, depth: 0, repeats: 5, kv_cache: 'q8_0' }
const row = {
  prefill: 154.694, prefill_min: 128.408, prefill_max: 161.307,
  decode: 65.717, decode_min: 63.4053, decode_max: 66.5435,
  peak_mib: 5514.05, avg_power_w: 48.32, batch: 512, layers: 999, offloaded: 33,
  devices: ['GPU-1'], backend: { flash_attn: 1, type_k: 'q8_0', n_ubatch: 512 },
}
const gpu = {
  id: 'GR-1', status: 'completed', kind: 'standard', code: 'E002', threads: 4,
  model: 'example.gguf', uuid: 'GPU-1', device_name: 'GPU', config, rows: [row],
}

test('KV-only change and multi-variable changes are distinguished against the selected baseline', () => {
  const a = comparisonRun(gpu)
  const b = comparisonRun({
    ...gpu, config: { ...config, kv_cache: 'q4_0' },
    rows: [{ ...row, decode: 66.116, decode_min: 65.4319, decode_max: 66.6357,
      backend: { flash_attn: 'on', type_k: 'q4_0' } }],
  })
  const c = comparisonRun({
    ...gpu, config: { ...config, kv_cache: 'f16', depth: 8192 },
    rows: [{ ...row, decode: 13.1496, decode_min: 12.9207, decode_max: 13.6845,
      backend: { flash_attn: -1, type_k: 'f16' } }],
  })
  const [x, y, z] = initialPoints([a, b, c])
  assert.deepEqual(changes(x, y), ['kv'])
  assert.deepEqual(changes(x, z), ['kv', 'depth', 'flash'])
  const [q8, q4, fp16] = [x, y, z].map(p => p.metrics.decode)
  assert.equal(changePercent(q8, q4).toFixed(2), '0.61')
  assert.equal(changePercent(q4, q8).toFixed(2), '-0.60')
  assert.equal(changePercent(q8, fp16).toFixed(2), '-79.99')
  assert.ok(overlaps(q8, q4))
  assert.ok(!overlaps(q8, fp16))
})

test('keeps weighted power and peak VRAM, uses only valid samples for ranges', () => {
  const samples = [
    { avg_power_w: 40, peak_mib: 5300 }, { avg_power_w: 60, peak_mib: 5514.05 },
    { avg_power_w: null, peak_mib: null }, { error: 'failed', avg_power_w: 90, peak_mib: 6000 },
  ]
  const { metrics } = comparisonRun({ ...gpu, samples }).points[0]
  assert.deepEqual(metrics.power, { value: 48.32, range: [40, 60] })
  assert.deepEqual(metrics.vram, { value: 5514.05, range: [5300, 5514.05] })
  assert.equal(changePercent(undefined, metrics.power), null)
  assert.equal(changePercent({ value: 0 }, metrics.power), null)
  assert.equal(changePercent(metrics.power, undefined), null)
  assert.equal(changePercent(metrics.power, { value: 0 }), -100)
})

test('CPU measurements and process peaks stay within the selected thread count', () => {
  const summary = [2, 4].flatMap(threads => ['prefill', 'decode'].map(phase => ({
    threads, phase, complete: true, count: 1, median_tokens_per_s: phase === 'prefill' ? 10 / threads : threads,
  })))
  const cpu = comparisonRun({
    status: 'completed', threads: [2, 4], repeats: 1, environment: {}, backend: { n_ubatch: 64 },
    summary, samples: [2, 4].map(threads => ({ phase: 'decode', threads, process_peak_mib: threads * 100 })),
  })
  assert.ok(cpu.legacy)
  assert.equal(cpu.points[0].config.ubatch, 64)
  assert.deepEqual(cpu.points[0].metrics, { prefill: { value: 5 }, decode: { value: 2 }, memory: { value: 200 } })
  assert.equal(cpu.points[1].metrics.memory.value, 400)
})

test('uses a common valid batch even when the scans are in different orders', () => {
  const scan = (batches) => comparisonRun({
    ...gpu, kind: 'single', code: 'E004', config: { ...config, repeats: 1 },
    rows: batches.map(batch => ({ ...row, batch, backend: {}, error: batch === 32 ? 'failed' : null })),
  })
  const a = scan([32, 64, 128, 512])
  assert.equal(a.skipped, 1)
  const [x, y] = initialPoints([a, scan([512, 128])])
  assert.equal(x.config.batch, 128)
  assert.equal(y.config.batch, 128)
  assert.equal(x.config.ubatch, 128)
  assert.equal(x.metrics.decode.range, undefined)
  assert.deepEqual(initialPoints([a, scan([256])]).map(p => p.config.batch), [64, 256])
})

test('concurrent throughput never appears as single-stream decode or per-request length', () => {
  const load = comparisonRun({ ...gpu, code: 'E006', kind: 'load', config: undefined,
    rows: [{ ...row, generated_tokens: 384, concurrency: 4, p95_ms: 200 }] })
  const { metrics, config: c } = load.points[0]
  assert.ok(load.legacy)
  assert.equal(c.generation, 32)
  assert.equal(c.window, 512)
  assert.equal(metrics.throughput.value, row.decode)
  assert.equal(metrics.p95.value, 200)
  assert.equal(metrics.decode, undefined)
  assert.equal(metrics.prefill, undefined)
})

test('hybrid and multi-GPU runs only attribute a level to devices used by that row', () => {
  const hybrid = comparisonRun({
    ...gpu, kind: 'hybrid', code: 'E003',
    rows: [{ ...row, layers: 0, offloaded: 0 }, { ...row, layers: 8, offloaded: 8 }],
  })
  assert.equal(hybrid.points[0].config.device, 'CPU')
  assert.equal(hybrid.points[1].config.offloaded, 8)
  const multi = comparisonRun({
    ...gpu, kind: 'multi', code: 'E007',
    devices: [{ uuid: 'GPU-1', name: 'One' }, { uuid: 'GPU-2', name: 'Two' }],
    rows: [row, { ...row, devices: ['GPU-1', 'GPU-2'] }],
  })
  assert.doesNotMatch(multi.points[0].config.device, /Two/)
  assert.match(multi.points[1].config.device, /One.*Two/)
  assert.deepEqual(changes(multi.points[0], multi.points[1]), ['device'])
})

test('excludes failed runs and unverified context levels', () => {
  assert.throws(() => comparisonRun({ ...gpu, status: 'cancelled' }))
  const context = { ...gpu, code: 'E005', kind: 'context', rows: [{ ...row, verified: false }] }
  assert.throws(() => comparisonRun(context))
  const valid = { ...row, context_tokens: 8192, verified: true, avg_power_w: null }
  const run = comparisonRun({ ...context, rows: [...context.rows, valid] })
  assert.equal(run.skipped, 1)
  assert.equal(run.points[0].config.depth, 8192)
  assert.equal(run.points[0].metrics.power, undefined)
  assert.equal(run.points[0].metrics.prefill, undefined)
})
