import test from 'node:test'
import assert from 'node:assert/strict'
import bench from '../src/motions/bench/index.js'
import {dragAxis,dragValue} from '../src/presentation/drag.js'
import {anchor,parts} from '../src/motions/bench/drag.js'

test('局部精调覆盖全部连续参数，默认统一使用动作包的范围与步长',()=>{
  const fields=bench.fields
  assert.deepEqual(Object.values(parts).flatMap(p=>p.keys).sort(),fields.map(f=>f.key).sort())
  for(const field of fields){
    const axis=dragAxis({x:2,y:0},{x:2,y:0},4)
    assert.equal(dragValue(axis,5000,0,field.min,field),field.max)
    assert.equal(dragValue(axis,-5000,0,field.max,field),field.min)
    assert.equal(dragValue(axis,5,0,field.min,field),field.min+field.step)
  }
})

test('同一拖动在反向投影下反向调节，垂直于运动方向的手势不改变读数',()=>{
  const grip=bench.fields.find(f=>f.key==='grip')
  const left=dragAxis({x:52,y:31},{x:12,y:31},8)
  const up=dragAxis({x:52,y:31},{x:52,y:-9},8)
  assert.equal(dragValue(left,40,0,76,grip),68)
  assert.equal(dragValue(up,40,0,76,grip),76)
  assert.equal(dragValue(up,0,40,76,grip),68)
})

test('控制点在完整帧与几何预览中对应同一位置',()=>{
  const model=bench.createModel()
  for(const preset of ['optimal','narrow','wide','diff','shrug']){
    const params=bench.makePreset(preset)
    for(const t of [0,.215,.51,.78,1]){
      const a=model.solve(params,t), b=model.geometry(params,t)
      for(const s of ['l','r'])for(const [name,def] of Object.entries(parts))
        for(const k of def.keys){
          const x=anchor(a,name,s,k),y=anchor(b,name,s,k)
          assert.ok(Math.hypot(x.x-y.x,x.y-y.y,x.z-y.z)<1e-7)
        }
    }
  }
})
