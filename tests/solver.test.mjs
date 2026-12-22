import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  createRig,
  parseGLB,
  defaults,
  depth,
  validate,
  version,
  V,
  ranges,
  sides,
} from '../src/motions/bench/solver.js'
const bytes = readFileSync(
  new URL('../assets/human-muscle-rig.glb', import.meta.url),
)
const rig = createRig(
  parseGLB(
    bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
  ),
)
const check = (v, limit = 1e-7) => assert.ok(Math.abs(v) < limit, String(v))
test('底部暂停、首尾连续', () => {
  for (const t of [0, 1]) assert.equal(depth(t), 0)
  for (const t of [0.46, 0.5, 0.56]) assert.equal(depth(t), 1)
})
test('骨骼实测位置、双手共杠与臂长保持，含边界和非对称', () => {
  let seed = 331,
    peak = 0,
    n = 0
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  for (let i = 0; i < 100; i++) {
    const p = defaults()
    for (const [key, [lo, hi]] of Object.entries(ranges))
      for (const obj of key in p ? [p] : [p.l, p.r])
        obj[key] =
          i === 0
            ? lo
            : i === 1
              ? hi
              : i < 30
                ? random() < 0.5
                  ? lo
                  : hi
                : Math.round(lo + (hi - lo) * random())
    for (let frame = 0; frame <= 100; frame++) {
      const pose = rig.solve(p, frame / 100)
      for (const a of rig.arms) {
        const { S, E, W, G } = pose[a.side]
        const dist = a.hand
          .localToWorld(V(0.023 * a.s, -0.065, 0.041))
          .distanceTo(G)
        check(dist)
        peak = Math.max(peak, dist)
        check(a.fore.getWorldPosition(V()).distanceTo(E))
        check(a.upper.getWorldPosition(V()).distanceTo(S))
        check(a.hand.getWorldPosition(V()).distanceTo(W))
        check(S.distanceTo(E) - a.a)
        check(E.distanceTo(W) - a.b)
        assert.ok(Number.isFinite(pose[a.side].flex))
      }
      check(pose.l.G.distanceTo(pose.r.G) - p.grip / 100)
      n++
    }
  }
  console.log(n, 'poses, max grip deviation (m)', peak)
})
test('改变左侧后缩带动左肩左肘，底部右侧和杠铃保持原位', () => {
  const p = defaults(),
    a = rig.solve(p, 0.51)
  p.l.retract = -8
  const b = rig.solve(p, 0.51)
  assert.ok(a.l.S.distanceTo(b.l.S) > 0.01)
  assert.ok(a.l.E.distanceTo(b.l.E) > 0.01)
  check(a.l.G.distanceTo(b.l.G))
  check(a.r.E.distanceTo(b.r.E))
})
test('肩胛锁定与不锁定', () => {
  const p = defaults()
  p.l.travel = 0
  const a = rig.solve(p, 0),
    b = rig.solve(p, 0.5)
  check(a.l.S.distanceTo(b.l.S))
  assert.ok(a.r.S.distanceTo(b.r.S) > 0.005)
})
test('配置往返和无效配置', () => {
  const data = { version, parameters: defaults() }
  assert.deepEqual(validate(JSON.parse(JSON.stringify(data))), defaults())
  for (const v of [-99, 84.5, null, '66', undefined, 999]) {
    data.parameters.grip = v
    assert.throws(() => validate(data))
  }
  assert.throws(() => validate({ version: 'unknown', parameters: defaults() }))
})
test('推起上提可单侧操作，峰值在 3.12 s，上回旋独立，回到基线', () => {
  const p = defaults()
  p.l.shrug = 15
  p.l.up = 10
  const low = rig.solve(p, 0.51),
    high = rig.solve(p, 0.78)
  check(low.l.lift)
  check(high.l.lift - 15)
  check(high.r.lift)
  check(high.l.up - 10)
  check(high.r.up - 4)
  check(rig.solve(p, 1).l.lift)
  const ref = defaults()
  ref.l.up = 10
  assert.ok(high.l.S.z < rig.solve(ref, 0.78).l.S.z)
  p.l.lift = 18
  check(rig.solve(p, 0.78).l.lift - 25)
})
test('模型具备每一对必需的肩胛肌，分色及高亮变化可区分', async () => {
  const { studies, studyColor, highlight, groupFor } = await import(
    '../src/motions/bench/muscles.js'
  )
  const { structures } = JSON.parse(
    readFileSync(new URL('../assets/human-muscle-rig.json', import.meta.url)),
  )
  for (const [id, study] of Object.entries(studies)) {
    for (const base of study.muscles) {
      assert.equal(groupFor(base), 2)
      assert.ok(studyColor(id, base))
      assert.equal(
        structures.filter((x) => x.base === base && x.triangles > 0).length,
        2,
      )
    }
  }
  assert.equal(studyColor('deep', 'trapezius_middle'), null)
  const a = rig.solve(defaults(), 0.5).l
  assert.ok(
    highlight('serratus_anterior', a, 0, 0) >
      highlight('serratus_anterior', a, 1, 0.5),
  )
})
