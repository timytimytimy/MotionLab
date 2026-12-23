import test from 'node:test'
import assert from 'node:assert/strict'
import bench from '../src/motions/bench/index.js'
import {decode,encode} from '../src/core/motion.js'
import {defaultStrength,strengths} from '../src/motions/bench/capacity.js'
import {sample} from '../src/motions/bench/tension.js'
import {estimate,trajectory} from '../src/motions/bench/comparison.js'
import {colorsFor} from '../src/motions/bench/heat-panel.js'
const model=bench.createModel()
const p=bench.makePreset('neutralScapula')
const opts={model,side:'l',kg:100,level:2,shift:-5,supported:true}
const at=(strength,t=.82)=>estimate(p,t,{...opts,strength})
test('100 kg 的激活上限随动作相位变化，力量不足清除颜色，力矩不变',()=>{
  const weak=at(1),enough=at(1.5),low=at(2,.51),high=at(2.5,.51)
  assert.equal(weak.heat.limited,true)
  assert.equal(weak.heat.required.toFixed(3),'1.332')
  assert.equal(low.heat.required.toFixed(3),'2.115')
  assert.ok(low.heat.limited&&!high.heat.error)
  assert.deepEqual(colorsFor(weak.heat),{})
  assert.deepEqual(weak.torque,enough.torque)
  assert.equal(enough.heat.sums[2].toFixed(2),'109.94')
  assert.equal(trajectory(p,'2',{...opts,strength:2})[102],null)
})
test('与 OpenSim 重建的 33 个主动发力列相符，激活下降时所需力不必变小',()=>{
  const x=at(2.5).heat,y=at(3).heat
  assert.ok(Math.abs(x.sums[2]-135.77215)<.001)
  assert.ok(Math.abs(y.sums[2]-135.77201)<.001)
  assert.ok(Math.abs(x.peaks[1]-.846781)<.0001)
  assert.ok(Math.abs(y.peaks[1]-.705651)<.0001)
  assert.ok(Math.abs(at(2).heat.sums[2]-128.71409)<.001)
})
test('默认力量支持 100 kg 的默认姿势、固定后缩及完整曲线，逐帧与求解器姿势一致',()=>{
  for(const key of ['optimal','still','neutralScapula']){
    const pose=bench.makePreset(key)
    const curve=trajectory(pose,'2',{...opts,strength:defaultStrength})
    assert.ok(curve.every(Number.isFinite))
    for(let i=0;i<=200;i+=5){
      const frame=model.solve(pose,i/200,{massKg:100})
      const actual=sample(pose,frame,100,2,-5,defaultStrength)
      assert.equal(curve[i],actual.sums[2])
      assert.ok(actual.peaks[1]<=1.00001)
    }
  }
})
test('重量插值保留当前力量，缺少网格或跨越力量边界不外推',()=>{
  const heat=kg=>estimate(p,.82,{...opts,strength:2.5,kg}).heat
  assert.ok(Math.abs(heat(90).sums[2]-(heat(80).sums[2]+heat(100).sums[2])/2)<.001)
  assert.ok(heat(121).error&&heat(15).error)
  assert.ok(estimate(p,.51,{...opts,strength:2,kg:90}).heat.error)
  assert.ok(estimate({...p,grip:68,touch:12},.82,{...opts,strength:3}).heat.sums.every(Number.isFinite))
  for(const key of ['wide','open','wrist','tucked','narrow']){
    const a=estimate(bench.makePreset(key),.82,{...opts,strength:2.5})
    assert.equal(a.heat.values?.length,33,key)
  }
})
test('导入和导出保留力量，拒绝未知倍率',()=>{
  for(const strength of strengths){
    const data=encode(bench,p,.82,{massKg:100,strength})
    assert.equal(decode(bench,data).extra.strength,strength)
  }
  for(const strength of [0,1.25,'2.5',5,null])assert.throws(()=>encode(bench,p,.82,{strength}))
})

import {ratios,ratioForStrength,strengthForRatio,minimumRatio} from '../src/motions/bench/capacity.js'
test('参考力量按 100 kg 标定，固定杠铃下两侧对照使用同档，外力矩不变',()=>{
  assert.equal(ratioForStrength(),1)
  assert.equal(ratios.length,13)
  const ref=bench.makePreset('optimal')
  for(const [i,r] of ratios.entries()){
    assert.equal(r,(8+i)/10)
    const strength=strengthForRatio(r)
    assert.equal(ratioForStrength(strength),r)
    const x=at(strength)
    assert.deepEqual(x.torque,at(defaultStrength).torque)
    assert.equal(x.heat.strength,strength)
    assert.ok(x.heat.peaks[1]<=1.00001)
    const y=estimate(ref,.82,{...opts,strength})
    assert.equal(y.heat.strength,strength)
    const saved=encode(bench,p,.82,{strengthRatio:r,massKg:100})
    assert.equal(decode(bench,saved).extra.strength,strength)
  }
  assert.equal(minimumRatio(at(strengthForRatio(.8),.51).heat.required),.9)
  assert.match(at(strengthForRatio(.8),.51).heat.error,/0\.9×/)
  assert.ok(!at(strengthForRatio(.9),.51).heat.error)
  assert.ok(Math.abs(at(strengthForRatio(2)).heat.peaks[1]-.42339)<.0001)
})
test('旧档位按原始单位迁移，新档位拒绝越界、冲突和无效步长',()=>{
  assert.deepEqual(strengths.map(s=>ratioForStrength(s)),[.8,.8,.8,1,1.2])
  for(const strengthRatio of [0,.7,.85,2.1,'1',null])
    assert.throws(()=>encode(bench,p,.82,{strengthRatio}))
  assert.throws(()=>encode(bench,p,.82,{strength:1,strengthRatio:1}))
})
