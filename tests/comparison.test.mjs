import {test} from 'node:test'
import assert from 'node:assert/strict'
import bench from '../src/motions/bench/index.js'
import {sample,regions} from '../src/motions/bench/tension.js'
import {difference,differenceColors,estimate,trajectory,value,mainKeys,extraKeys} from '../src/motions/bench/comparison.js'
import {neutral} from '../src/render/palette.js'
import {chartPaths} from '../src/motions/bench/compare-chart.js'

const model=bench.createModel()
const options={kg:40,side:'l',shift:-5,level:2,model,supported:true}
const optimal=bench.makePreset('optimal'),zero=bench.makePreset('neutralScapula')
test('肩胛示例对比动态最优，不将固定后缩或固定方向作为结论',()=>{
  const a=estimate(zero,.82,options),b=estimate(optimal,.82,options)
  assert.equal(difference(value(a,'2'),value(b,'2'),'2').text,'↑ 6.8%')
  assert.equal(difference(value(a,'major'),value(b,'major'),'major').text,'↓ 5.1%')
  assert.equal(difference(value(a,'E'),value(b,'E'),'E').text,'↑ 15.7%')
  assert.ok(value(estimate(zero,.78,options),'2')<value(estimate(optimal,.78,options),'2'))
  const palette=differenceColors(a,b)
  // +6.8% here is only 3.89 N. Keep the table precise and the tint neutral.
  assert.ok(Math.abs(value(a,'2')-value(b,'2'))<10)
  assert.equal(palette.pectoralis_minor,neutral)
  const higher=differenceColors(estimate(optimal,.75,options),estimate(zero,.75,options)).pectoralis_minor
  assert.ok((higher>>16)>(higher&255))
  assert.notEqual(palette.pectoralis_major_clavicular,neutral)
  assert.ok((palette.pectoralis_major_clavicular>>16)<(palette.pectoralis_major_clavicular&255))
  assert.equal(new Set([...mainKeys,...extraKeys]).size,regions.length+1)
})
test('曲线与完整求解器在下放、停顿、推起和锁定的同帧读数一致',()=>{
  for(const p of [optimal,zero,bench.makePreset('narrow')]){
    for(const key of ['2','major','S','E','W']){
      const curve=trajectory(p,key,options)
      for(const i of [0,43,102,156,164,200]){
        const frame=model.solve(p,i/200,{massKg:40})
        const full={heat:sample(p,frame,40),torque:frame.moments.l}
        assert.equal(curve[i],value(full,key))
      }
    }
  }
})
test('无张力数据不产生伪差值，外力矩仍然可用，近零基准用绝对差',()=>{
  const opt={...options,kg:100}
  assert.ok(trajectory(optimal,'2',opt).every(v=>v===null))
  assert.ok(trajectory(optimal,'E',opt).every(Number.isFinite))
  assert.equal(difference(null,20,'2').text,'—')
  assert.equal(difference(0,0,'2').text,'持平')
  assert.equal(difference(18,0,'2').text,'↑ 18.0 N')
  const c=chartPaths([1,2,null,4],[2,1,2,4])
  assert.equal(c.live.split('M').length,3)
  assert.ok(c.areas.every(x=>x&&!x.includes('NaN')))
  assert.equal(chartPaths([null,null],[null,null]).live,'')
})
test('默认重量为 100 kg，外力矩按重量缩放，张力不跨范围外推',()=>{
  const start=model.solve(optimal,.82)
  assert.equal(start.equipment.bar.massKg,100)
  const heavy=estimate(optimal,.82,{...options,kg:start.equipment.bar.massKg})
  const light=estimate(optimal,.82,options)
  for(const k of ['S','E','W'])assert.ok(Math.abs(value(heavy,k)-2.5*value(light,k))<1e-8)
  assert.equal(value(heavy,'2'),null)
  assert.ok(value(light,'2')>0)
})
