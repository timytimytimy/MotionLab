import test from 'node:test'
import assert from 'node:assert/strict'
import {resolveLoads,createSimulation,track,change} from '../src/simulation/kernel.js'
import bench from '../src/motions/bench/index.js'
import demo from '../src/motions/elbow-demo/index.js'
import {sample} from '../src/motions/bench/tension.js'

const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-8,x+' != '+y)

test('多处接触先按传力路径累加有符号三维力矩，再求模长',()=>{
  const points={hip:[0,0,0],knee:[0,-.5,0]}
  const contacts=[
    {point:[1,-1,0],forceN:[0,50,0],path:['hip','knee']},
    {point:[-1,0,0],forceN:[0,50,0],path:['hip']},
    {point:[0,2,0],forceN:[0,0,4],coupleNm:[0,3,0],path:['hip']},
  ]
  const result=resolveLoads({points,contacts})
  assert.deepEqual(result.momentsNm.hip,[8,3,0])
  near(result.magnitudesNm.hip,Math.sqrt(73))
  assert.equal(result.magnitudesNm.knee,50)
  for(const path of [[],['knee','knee'],['unknown']])
    assert.throws(()=>resolveLoads({points,contacts:[{...contacts[0],path}]}))
  assert.throws(()=>resolveLoads({points,contacts:[{...contacts[0],point:[0,NaN,0]}]}))
})

test('同一套内核以实际秒数采样，导数在端点留空，缺值不参与比较',()=>{
  const engine=createSimulation({duration:2,pose:(_,t)=>({t}),loads:()=>({})})
  const frames=[...engine.cycle({}, {steps:4})]
  assert.deepEqual(frames.map(f=>f.simulation.seconds),[0,.5,1,1.5,2])
  const curve=track(frames,f=>[4*f.t*f.t,0,0])
  assert.equal(curve[0].velocityMps,null)
  assert.equal(curve.at(-1).accelerationMps2,null)
  assert.deepEqual(curve[2].velocityMps,[2,0,0])
  assert.deepEqual(curve[2].accelerationMps2,[2,0,0])
  assert.throws(()=>[...engine.cycle({},{steps:0})])
  assert.throws(()=>engine.solve({},NaN))
  assert.deepEqual(change(null,1),{delta:null,direction:null})
  assert.deepEqual(change(9,10,1),{delta:-1,direction:0})
  assert.equal(change(-2,1).direction,-1)
})

test('卧推周期输出与叉积、肌力表、原方案和序列化结果一致',()=>{
  const model=bench.createModel()
  for(const name of Object.keys(bench.presets)){
    const p=bench.makePreset(name)
    for(const frame of model.cycle(p,{steps:10})){
      const s=frame.simulation
      assert.equal(s.schema,'motionlab.simulation/1')
      near(s.seconds,frame.t*bench.duration)
      for(const side of ['l','r']){
        const {contacts,points,momentsNm}=s.chains[side]
        assert.equal(contacts[0].forceN[1],-490.5)
        for(const k of ['S','E','W']){
          const dx=frame[side].G.x-points[k][0], dz=frame[side].G.z-points[k][2]
          near(momentsNm[k][0],490.5*dz)
          near(momentsNm[k][2],-490.5*dx)
          near(frame.moments[side][k],490.5*Math.hypot(dx,dz))
        }
      }
      const heat=sample(p,frame,100,2,-5,2.5), result=s.recruitment
      if(heat.error){
        assert.equal(result.status,'unavailable')
        assert.equal(result.error,heat.error)
        assert.equal(result.activeN,undefined)
      }else{
        assert.equal(result.status,'ok')
        assert.equal(result.activeN['胸小肌'],heat.sums[2])
        assert.deepEqual(Object.values(result.activeN),Array.from(heat.values))
        assert.deepEqual(result.sums,heat.sums)
      }
      assert.equal(JSON.stringify(JSON.parse(JSON.stringify(s))),JSON.stringify(s))
    }
  }
})

test('屈肘和卧推共享时间和传力内核，屈肘没有肌肉标签时不套用卧推结果',()=>{
  const m=demo.createModel(),p=demo.makePreset('normal')
  const a=m.solve(p,.5,{massKg:5}),b=m.solve(p,.5,{massKg:10})
  assert.equal(a.simulation.seconds,1.5)
  assert.ok(a.moments.l.elbow>0)
  near(b.moments.l.elbow,2*a.moments.l.elbow)
  assert.equal(b.simulation.recruitment.status,'unsupported')
  const model=bench.createModel(),q=bench.makePreset('optimal')
  assert.equal(model.solve(q,.51,{muscles:false}).simulation.recruitment.status,'skipped')
  assert.equal(model.solve(q,.51,{strength:3}).simulation.recruitment.strength,3)
})
