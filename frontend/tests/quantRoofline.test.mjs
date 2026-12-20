import assert from 'node:assert/strict'
import test from 'node:test'
import { weightReferences, weightSeries } from '../src/quantRoofline.ts'

test('single-token weight reads include GGML block overhead', () => {
  const rows = weightReferences(100, 1000, 'GFLOP/s')
  assert.deepEqual(rows.map((r) => [r.name, r.bpw]), [
    ['FP32', 32], ['FP16', 16], ['Q8_0', 8.5], ['Q4_0', 4.5], ['Q3_K', 3.4375],
  ])
  for (const r of rows) {
    assert.equal(r.intensity, 16 / r.bpw)
    assert.equal(r.rate, 100 * r.intensity)
  }
})

test('GPU values use TFLOP/s and respect the selected floating-point ceiling', () => {
  const rows = weightReferences(320, 1.2, 'TFLOP/s')
  assert.deepEqual(rows.map((r) => r.rateLabel), [
    '0.160 TFLOP/s', '0.320 TFLOP/s', '0.602 TFLOP/s', '1.138 TFLOP/s', '1.200 TFLOP/s',
  ])
  const [line] = weightSeries(rows.filter((r) => r.name === 'Q3_K'), 0.01)
  assert.equal(line.id, 'weight-Q3_K')
  assert.deepEqual(line.data[1], [512 / 110, 1.2])
})

test('missing bandwidth or peak produces no estimated points', () => {
  assert.deepEqual(weightReferences(null, 10, 'TFLOP/s'), [])
  assert.deepEqual(weightReferences(10, null, 'GFLOP/s'), [])
})
