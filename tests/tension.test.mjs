import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import bench from '../src/motions/bench/index.js'
import {regions,sample,cellRegion,maxima} from '../src/motions/bench/tension.js'
import {heatTint} from '../src/motions/bench/heat-panel.js'
import {depth} from '../src/motions/bench/solver.js'
import {decode,encode} from '../src/core/motion.js'
import data from '../src/motions/bench/heat.json' with {type:'json'}
import meta from '../assets/human-muscle-rig.json' with {type:'json'}

const model=bench.createModel()
const result=(p,t,kg=40,level=2)=>sample(p,model.solve(p,t,{massKg:kg}),kg,level)
test('每条肌束只汇总一次，每个可见区域有双侧网格',()=>{
  assert.equal(regions.length,22)
  assert.deepEqual(regions.flatMap(r=>r[1]).sort((a,b)=>a-b),Array.from({length:33},(_,i)=>i))
  for(const name of Object.keys(cellRegion)){
    for(const side of ['left','right'])assert.ok(meta.structures.some(s=>s.base===name&&s.side===side&&s.layer==='muscles'))
  }
  assert.equal(data.names[23],'PectoralisMinor')
  assert.equal(heatTint(0),0xf6deba)
  assert.equal(heatTint(1),0x950020)
})

test('全部 2592 个稳定实验采样点逐束回读与原表一致',()=>{
  const p=bench.makePreset('still')
  let count=0
  for(const kg of [16,32,40]){
    const csv=readFileSync(new URL('../experiments/scapula/results/stability_'+kg+'.csv',import.meta.url),'utf8').trim().split(/\r?\n/)
    assert.deepEqual(csv.shift().split(',').slice(-33),data.names)
    for(const line of csv){
      const nums=line.split(',').map(Number)
      const [,shift,t,retract,level]=nums
      const x=sample(p,{t,k:depth(t),r:{retract}},kg,level,shift)
      assert.equal(x.interpolated,false)
      nums.slice(-33).forEach((v,i)=>assert.ok(Math.abs(x.values[i]-v)<.0001))
      assert.ok(x.ratios.every(v=>v>=0&&v<=1))
      assert.ok(x.ratios.every((v,i)=>maxima[i]>=.01||v===0))
      count++
    }
  }
  assert.equal(count,2592)
})
test('胸小肌读数、组合插值、下放同深度和稳定对照',()=>{
  const p=bench.makePreset('neutralScapula')
  const a=result(p,.82)
  assert.equal(a.sums[2].toFixed(2),'61.23')
  assert.equal(result(bench.makePreset('still'),.82).sums[2].toFixed(2),'44.68')
  assert.equal(result(p,.82,40,0).sums[2].toFixed(2),'26.11')
  const b=result(p,.82,32)
  const d=result(p,.82,36)
  assert.ok(d.interpolated)
  d.values.forEach((v,i)=>assert.ok(Math.abs(v-(a.values[i]+b.values[i])/2)<1e-6))
  const down=result(p,(1-.82)*.46/.44)
  assert.ok(down.mirrored)
  assert.ok(Math.abs(down.sums[2]-a.sums[2])<1e-5)
  p.grip=71
  p.l.flare=p.r.flare=62
  const mixed=result(p,.803,30)
  assert.ok(mixed.interpolated&&mixed.values.every(Number.isFinite))
  assert.notEqual(mixed.sums[2],d.sums[2])
  for(const name of ['open','wide','wrist','tucked','narrow']){
    const v=result(bench.makePreset(name),.82,32)
    assert.equal(v.values.length,33)
  }
})
test('锁定附近、非对称、超出网格和欠定组合不沿用上一帧的值',()=>{
  const p=bench.makePreset('still')
  for(const v of [result(p,0),result(p,.82,100),result(bench.makePreset('shrug'),.82),
    result(bench.makePreset('diff'),.82),result({...p,grip:60,touch:16},.82),result(bench.makePreset('narrow'),.51)]){
    assert.ok(v.error)
    assert.equal(v.values,undefined)
  }
})
test('旧方案兼容且新方案保存稳定和偏移档位',()=>{
  const p=bench.makePreset('still')
  const settings={massKg:32,heatLevel:0,heatShift:5}
  assert.deepEqual(decode(bench,encode(bench,p,.82,settings)).extra,settings)
  assert.deepEqual(decode(bench,encode(bench,p,.82,{massKg:100})).extra,{massKg:100})
  assert.throws(()=>encode(bench,p,.82,{heatLevel:4}))
})
