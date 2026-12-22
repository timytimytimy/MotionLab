import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRig, parseGLB, defaults, validate, V } from '../src/motions/bench/solver.js'
import {
  moments,
  sampleCycle,
  joints,
  readMass,
  handForce,
} from '../src/motions/bench/moments.js'
const raw = readFileSync(
  new URL('../assets/human-muscle-rig.glb', import.meta.url),
)
const rig = createRig(
  parseGLB(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)),
)
const curves = (p) => sampleCycle((p, t) => rig.solve(p, t, true), p)
const close = (x, y) => assert.ok(Math.abs(x - y) < 1e-8, x + ' vs ' + y)
test('单手受力、距离及单位，沿重力方向平移不改变结果', () => {
  const a = {
    S: V(0, 0, 0),
    E: V(0.03, 2, 0),
    W: V(0.03, 10, 0.04),
    G: V(0.03, 0, 0.04),
  }
  close(handForce(100), 490.5)
  const m = moments(a, 100)
  close(m.S, 24.525)
  close(m.E, 19.62)
  close(m.W, 0)
  a.G.y += 0.94
  assert.deepEqual(moments(a, 100), m)
  assert.deepEqual(moments(a, 0), { S: 0, E: 0, W: 0 })
})
test('不同握距的曲线与真实逐帧骨架、叉乘和两侧镜像一致', () => {
  for (const [grip, targets] of [
    [50, [86.2, 66.8, 9.3]],
    [66, [112.9, 38, 7]],
    [80, [141.1, 47.7, 5.9]],
  ]) {
    const p = { ...defaults(), grip },
      c = curves(p)
    const rounded = joints.map((k) => +(100 * c.l[k].peak).toFixed(1))
    assert.deepEqual(rounded, targets)
    for (let i = 0; i <= 400; i++) {
      const a = rig.solve(p, i / 400).l
      for (const k of joints) {
        close(c.l[k].values[i], c.r[k].values[i])
        close(
          c.l[k].values[i] * 100,
          a.G.clone()
            .sub(a[k])
            .cross(V(0, -490.5, 0))
            .length(),
        )
      }
    }
    for (const k of joints) {
      close(c.l[k].peak, Math.max(...c.l[k].values))
      close(c.l[k].peak * 120, moments(rig.solve(p, c.l[k].time).l, 120)[k])
    }
  }
})
test('改变左腕背伸只改左侧目标，外力矩随握杠姿态变化', () => {
  const p = defaults(),
    c = curves(p)
  p.l.palm = 18
  const changed = curves(p)
  assert.ok(changed.l.W.peak > c.l.W.peak)
  close(rig.solve(p,.5).r.extension, 15)
  close(rig.solve(p,.5).l.extension, 18)
  const a = rig.solve(p, 0.5)
  for (const k of joints)
    close(moments(a.l, 150)[k], moments(a.l, 100)[k] * 1.5)
})
test('旧版方案默认 100 kg、背伸 15°，拒绝越界和无效输入', () => {
  const data = JSON.parse(
    readFileSync(new URL('../examples/left-scapula.json', import.meta.url)),
  )
  assert.equal(readMass(data.massKg), 100)
  assert.equal(validate(data).l.palm, 15)
  assert.equal(readMass(122.5), 122.5)
  for (const v of [NaN, null, '100', -1, 501, 35.05])
    assert.throws(() => readMass(v))
  data.parameters.l.palm = 60
  assert.throws(() => validate(data))
})

import { presets, makePreset } from '../src/motions/bench/presets.js'
import optimum from '../src/motions/bench/optimum.json' with { type: 'json' }
import { version, ranges } from '../src/motions/bench/solver.js'
test('动作示例独立加载，编辑与自定义恢复互不覆盖', () => {
  for (const key of Object.keys(presets)) {
    const parameters = makePreset(key)
    assert.deepEqual(validate({ version, parameters }), parameters)
    assert.ok(!('camera' in presets[key]) && !('time' in presets[key]))
    for (const t of [0.12, 0.51, 0.78])
      assert.ok(rig.solve(parameters, t).clamp < 1e-8)
  }
  const copy = makePreset('diff')
  const custom = makePreset('custom', copy)
  custom.l.flare = 71
  assert.equal(copy.l.flare, optimum.best.flare)
  assert.equal(custom.r.flare, optimum.best.flare)
  assert.equal(custom.l.retract, -5)
  assert.equal(makePreset('wrist').l.palm, 0)
  assert.equal(makePreset('wide').grip, 84)
  assert.equal(makePreset('narrow').grip, 48)
  assert.equal(makePreset('open').l.flare, 80)
  assert.equal(makePreset('tucked').r.flare, 35)
  assert.equal(rig.solve(makePreset('shrug'), 0.78).l.lift, 15)
})
test('三种搜索结果覆盖四个滑杆的整数范围，回放 401 帧验证峰值与总和', () => {
  for (const [k, values] of Object.entries(optimum.grid)) {
    const [lo, hi] = ranges[k]
    assert.deepEqual(
      values,
      Array.from({ length: hi - lo + 1 }, (_, i) => lo + i),
    )
  }
  assert.equal(optimum.total, 2448810)
  assert.equal(optimum.aligned,349)
  assert.equal(optimum.matched,653)
  assert.equal(optimum.overlap,0)
  assert.ok(optimum.greedy.peak[0] < optimum.best.peak[0])
  assert.ok(optimum.greedy.tilt<=optimum.limitDeg)
  for (const [key, result] of [
    ['optimal', optimum.best],
    ['greedy', optimum.greedy],
    ['reference',optimum.reference],
  ]) {
    const p = makePreset(key),
      data = curves(p)
    assert.deepEqual(p.l, p.r)
    const a=rig.solve(p,.5).l
    close(a.abduction,result.abd)
    close(a.inner,result.inner)
    assert.ok(a.abduction>=60 && a.abduction<=75)
    if(key==='reference')assert.ok(a.inner>=70 && a.inner<=90 && result.tilt<=12)
    assert.equal(p.stop, 0)
    for (const arm of [data.l, data.r]) {
      const values = joints.map((k) => arm[k].peak * 100)
      values.forEach((v, i) => assert.ok(Math.abs(v - result.peak[i]) < 0.001))
      assert.ok(Math.abs(values.reduce((a, b) => a + b) - result.sum) < 0.001)
    }
  }
})

test('所有对照示例从约束最优出发，只修改指定参数',()=>{
  assert.ok(!('base' in presets))
  const standard=makePreset('optimal')
  assert.deepEqual(makePreset('custom'),standard)
  for (const [key,spec] of Object.entries(presets)){
    const expected=structuredClone(standard)
    Object.assign(expected,spec.bar)
    Object.assign(expected.l,spec.arm,spec.left)
    Object.assign(expected.r,spec.arm)
    assert.deepEqual(makePreset(key),expected)
  }
})
test('默认方案在推起前 80% 的三维偏角不超过 7°，锁定不强制拉直',()=>{
  const p=makePreset('optimal')
  let max=0
  for(let i=0;i<=800;i++){
    const t=1-.44*Math.acos(2*i/1000-1)/Math.PI
    const pose=rig.solve(p,t)
    for(const arm of [pose.l,pose.r])max=Math.max(max,arm.tilt)
    close(pose.l.frontTilt,pose.r.frontTilt)
  }
  assert.ok(max<=optimum.limitDeg)
  assert.ok(rig.solve(p,1).l.tilt>optimum.limitDeg)
  const {l}=rig.solve(p,.78)
  assert.ok(Math.abs(l.W.x-l.E.x)<.027)
  assert.ok(l.tilt<7)
  const indexSpan=rig.bones.index_02_l.getWorldPosition(V()).x-rig.bones.index_02_r.getWorldPosition(V()).x
  assert.ok(Math.abs(indexSpan-.72)<.001)
})
test('从完整三维骨架独立复测腕角，覆盖所有预设和 0°、90° 边界',()=>{
  const asymmetric=defaults()
  asymmetric.l.palm=0
  asymmetric.r.palm=90
  const cases=Object.keys(presets).map(k=>[k,makePreset(k)])
  cases.push(['asymmetric',asymmetric])
  for(const [key,p] of cases){
    for(let i=0;i<=400;i++){
      const real=rig.solve(p,i/400)
      for(const s of ['l','r']){
        const point=k=>rig.bones[k+'_'+s].getWorldPosition(V())
        const W=point('hand'),E=point('forearm'),M=point('middle_01')
        const F=W.clone().sub(E),H=M.clone().sub(W)
        const angle=Math.atan2(F.z*H.y-F.y*H.z,F.y*H.y+F.z*H.z)*180/Math.PI
        assert.ok(Math.abs(angle-p[s].palm)<1e-5)
        assert.ok(Math.abs(real[s].extension-angle)<1e-5)
        if(key==='optimal'||key==='greedy'||key==='reference'){
          const O=real[s].G.clone().sub(W)
          assert.ok(O.y*F.y+O.z*F.z>0)
          assert.ok(Math.abs(O.y*F.z-O.z*F.y)/Math.hypot(F.y,F.z)<=.0145)
          assert.ok(O.y>0)
        }
      }
    }
  }
})
test('不将旧版带符号倾角当作腕背伸，拒绝新版越界值',()=>{
  const parameters=defaults()
  parameters.r.palm=-15
  assert.equal(validate({version:'motionlab.bench/1',parameters}).r.palm,15)
  for(const angle of [-15,-1,91,120,NaN]){
    parameters.r.palm=angle
    assert.throws(()=>validate({version,parameters}))
    assert.throws(()=>rig.solve(parameters,.5))
  }
})

test('同一腕角，两种落点策略对肩、肘、腕的影响可复算',()=>{
  const p=makePreset('optimal')
  const base=rig.solve(p,.51)
  p.l.palm=p.r.palm=7
  const b=rig.solve(p,.51)
  const c=rig.solve({...p,follow:false},.51)
  close(c.z,base.z)
  assert.ok(Math.abs(b.l.W.z-base.l.W.z)<1e-7)
  assert.ok(b.z-base.z>.014)
  const m=moments(base.l,100),linked=moments(b.l,100),fixed=moments(c.l,100)
  close(fixed.S,m.S)
  assert.ok(linked.S>m.S+3 && linked.E>m.E+4 && linked.W>m.W+4)
  for (const k of joints)close(linked[k],curves(p).l[k].values[204]*100)
  const single=makePreset('optimal')
  single.r.palm=8
  const d=rig.solve(single,.5)
  assert.ok(Math.abs(d.l.W.z+d.r.W.z-base.l.W.z-base.r.W.z)<2e-7)
  for(let i=0;i<=400;i++){
    const q=rig.solve(single,i/400)
    close(q.l.G.z,q.r.G.z)
    close(q.l.G.distanceTo(q.r.G),single.grip/100)
    close(q.z,d.contact*q.k)
  }
  p.l.palm=p.r.palm=90
  const end=rig.solve(p,.5)
  assert.ok(end.limited)
  close(end.contact,.05)
})
test('旧配置保持固定落点，联动配置导出往返',()=>{
  const parameters=makePreset('reference')
  assert.deepEqual(validate({version,parameters}),parameters)
  delete parameters.follow
  delete parameters.anchor
  assert.equal(validate({version,parameters}).follow,false)
  assert.throws(()=>validate({version,parameters:{...parameters,anchor:91}}))
  assert.throws(()=>validate({version,parameters:{...parameters,follow:'true'}}))
})
