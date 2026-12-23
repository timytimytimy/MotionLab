import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import bench from '../src/motions/bench/index.js'
import {supportsTension,regions,sample,cellRegion,maxima} from '../src/motions/bench/tension.js'
import {heatTint,colorsFor,minorDifference} from '../src/motions/bench/heat-panel.js'
import {depth} from '../src/motions/bench/solver.js'
import {decode,encode} from '../src/core/motion.js'
import data from '../src/motions/bench/heat.json' with {type:'json'}
import meta from '../assets/human-muscle-rig.json' with {type:'json'}

const model=bench.createModel()
const result=(p,t,kg=40,level=2)=>sample(p,model.solve(p,t,{massKg:kg}),kg,level)
test('卧推张力支持核对过的男性骨架，其他人体不套用旧表',()=>{
  const p=bench.makePreset('optimal')
  const frame=model.solve(p,.215,{massKg:100})
  assert.equal(frame.bodyId,meta.name+'@'+meta.version)
  assert.equal(meta.compatibility.skeletonSha256,'77fe0fd01d9eaac8ba2f59b14d4428666cad62f4aa0f67fb95bd8b10114644a0')
  assert.ok(supportsTension(frame.bodyId))
  assert.ok(supportsTension('human-muscle-rig@1.0.0'))
  assert.ok(!supportsTension('other@1.1.0'))
  assert.ok(!supportsTension('human-muscle-rig@2.0.0'))
  const heat=sample(p,frame,100,2,-5,2.5)
  assert.ok(heat.sums[0]>0)
  assert.ok(Number.isInteger(colorsFor(heat).latissimus_dorsi))
})

test('每条肌束只汇总一次，每个可见区域有双侧网格',()=>{
  assert.equal(regions.length,22)
  assert.deepEqual(regions.flatMap(r=>r[1]).sort((a,b)=>a-b),Array.from({length:33},(_,i)=>i))
  for(const name of Object.keys(cellRegion)){
    for(const side of ['left','right'])assert.ok(meta.structures.some(s=>s.base===name&&s.side===side&&s.layer==='muscles'))
  }
  assert.equal(data.names[23],'PectoralisMinor')
  assert.equal(heatTint(0),0xf8baa3)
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
test('非对称、超出网格和欠定组合不沿用上一帧的值',()=>{
  const p=bench.makePreset('still')
  for(const v of [result(p,.82,100),result(bench.makePreset('shrug'),.82),
    result(bench.makePreset('diff'),.82),result({...p,grip:60,touch:16},.82),result(bench.makePreset('narrow'),.51)]){
    assert.ok(v.error)
    assert.equal(v.values,undefined)
    assert.deepEqual(colorsFor(v),{})
  }
})
test('旧方案兼容且新方案保存稳定和偏移档位',()=>{
  const p=bench.makePreset('still')
  const settings={massKg:32,heatLevel:0,heatShift:5}
  assert.deepEqual(decode(bench,encode(bench,p,.82,settings)).extra,settings)
  assert.deepEqual(decode(bench,encode(bench,p,.82,{massKg:100})).extra,{massKg:100})
  assert.throws(()=>encode(bench,p,.82,{heatLevel:4}))
})

test('默认全程与对照动作锁定时保留可行张力，臂长适配仅用于近顶端',()=>{
  const p=bench.makePreset('optimal')
  for(let i=0;i<=100;i++){
    const v=result(p,i/100)
    assert.ok(!v.error,'t='+i)
    assert.ok(v.lowerMm>=0 && v.lowerMm<=60)
    assert.ok(v.values.every(x=>x>=0&&Number.isFinite(x)))
    if(i>12&&i<89)assert.equal(v.lowerMm,0)
  }
  for(const key of ['optimal','still','neutralScapula','wide','narrow','tucked','wrist','open']){
    const p=bench.makePreset(key)
    const top=result(p,1)
    assert.ok(top.lowerMm>0)
    assert.deepEqual(top.sums,result(p,0).sums)
    assert.ok(top.sums[1]>0)
    assert.notEqual(colorsFor(top).pectoralis_major_sternocostal,heatTint(0))
    assert.notDeepEqual(top.sums,result(p,.90).sums)
  }
})
test('伸肘辅助取有符号执行器力矩负向分量，长头仍显示自身解',()=>{
  const p=bench.makePreset('still')
  const push=result(p,.78),top=result(p,1)
  assert.equal(push.extensionNm.toFixed(2),'21.73')
  assert.equal(push.sums[6].toFixed(2),'0.00')
  assert.equal(colorsFor(push).triceps_medial,colorsFor(push).triceps_lateral)
  assert.notEqual(colorsFor(push).triceps_medial,heatTint(0))
  assert.ok(top.elbowNm>0 && top.extensionNm===0 && top.sums[6]>0)
  assert.equal(colorsFor(top).triceps_medial,heatTint(0))
  assert.notEqual(colorsFor(top).triceps_long,heatTint(0))
})
test('胸小肌按同一帧、同一重量和约束对照，允许出现相反的变化',()=>{
  const p=bench.makePreset('neutralScapula')
  for(const [t,delta] of [[.82,'16.54'],[.78,'-21.04']]){
    const pose=model.solve(p,t,{massKg:40})
    const v=result(p,t)
    assert.equal(minorDifference(p,pose,40,2,-5,v).toFixed(2),delta)
    assert.notEqual(colorsFor(v).pectoralis_minor,colorsFor(result(bench.makePreset('still'),t)).pectoralis_minor)
  }
})

test('默认开肘 59° 全程可插值，组合缺测时指出冲突项，恢复后继续显示张力',()=>{
  const p=bench.makePreset('optimal')
  p.r.flare=p.l.flare=59
  const at=t=>sample(p,model.solve(p,t,{massKg:100}),100,2,-5,2.5)
  for(let i=0;i<=200;i++)assert.ok(at(i/200).interpolated)
  p.touch=16
  assert.match(at(.51).error,/开肘偏好、基准落点.*暂无张力数据.*基准落点 9 cm/)
  assert.equal(p.touch,16)
  p.touch=9
  assert.ok(at(.51).sums)
  p.grip=68
  assert.ok(at(.51).sums)
  p.r.palm=p.l.palm=20
  p.stop=5
  assert.match(at(.51).error,/掌心握距、开肘偏好、腕背伸、底部抬高.*腕背伸 19°、底部抬高 0 cm/)
  p.grip=76
  p.l.flare=p.r.flare=75
  assert.match(at(.51).error,/腕背伸、底部抬高.*恢复底部抬高 0 cm/)
})
