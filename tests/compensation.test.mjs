import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {plan} from '../src/simulation/compensation.js'
import {recruitMuscles} from '../src/simulation/recruitment.js'
import {properties,bundles} from '../src/families/lower-body/recruit.js'
import {liftPlan} from '../src/families/lower-body/compensation.js'
import squat from '../src/motions/squat/index.js'
import pull from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import bench from '../src/motions/bench/index.js'
import {queries} from '../src/motions/bench/solve-queries.js'
import {neutral} from '../src/motions/bench/effort.js'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
test('P3 · signed passive moment, fixed capacity and explicit matching',()=>{
 const input={arms:[[-.1]],passive:[10],capacity:[100],demand:[-12]}
 assert.equal(recruitMuscles(input).error,'capacity')
 const r=recruitMuscles({...input,match:true})
 assert.ok(Math.abs(r.y[0]-110)<1e-5&&r.stats.peak>1)
 const p=bench.makePreset(bench.initial)
 assert.equal(queries(p,1,122).current.demand.matchLoad,false)
 assert.ok(queries({...p,mode:'capacity'},1,122).current.demand.matchLoad)
 p.effort={...neutral,fixedCapacity:true}
 assert.equal(queries(p,1,122).current.demand.matchLoad,false)
 assert.throws(()=>squat.readExtra({recruitment:{backLimit:-1}}))
})
test('P3 · rectify sampled rectus femoris endpoint without losing boundary flags',()=>{
 for(let angle=130;angle<=140;angle+=.5){
  const r=properties([120,-30,angle,35])
  assert.ok(r.arms[bundles.indexOf('recfem')][2]<-.02)
  if(angle>139)assert.ok(r.limited.includes('knee_angle'))
 }
})
test('P4 · two directions of compensation retain task and re-solve locked state',async()=>{
 const model=squat.createModel(),pose=squat.makePreset('high')
 model.local.connect(()=>{},bytes)
 const settings={...squat.readExtra({}),coupling:squat.display.defaultCoupling}
 const original=structuredClone({pose,settings})
 for(const mode of ['core','quad']){
  const r=await liftPlan(squat,model,pose,settings,mode)
  const c=r.candidates[0]
  assert.equal(r.total,45)
  assert.equal(c.pose.depth,pose.depth)
  assert.equal(c.pose.stance,pose.stance)
  assert.equal(c.settings.fixedCapacity,true)
  assert.ok(c.score<r.locked.score)
  if(mode==='core'){
   assert.equal(r.locked.reason,'背伸能力超限')
   assert.ok(c.values[6]>r.before.values[6]&&c.values[4]<100)
   assert.equal(c.pose.shin,44)
  }else{
   assert.ok(c.values[5]>r.before.values[5]&&c.values[6]<r.before.values[6])
   assert.equal(c.pose.shin,28)
  }
  const f=model.solve(c.pose,.5,c.settings)
  assert.equal(f.simulation.recruitment.l.sums[1],c.values[6])
  assert.ok(f.simulation.support.residual.balanced)
 }
 assert.deepEqual({pose,settings},original)
 assert.throws(()=>liftPlan(squat,model,{...pose,shift:3},settings,'core'),/横移/)
 model.local.dispose()
})
test('P4 · lift-off respects grip, back limits and no silent strength gain',async()=>{
 for(const m of [pull,sumo]){
  const model=m.createModel(),p=m.makePreset(m.initial)
  model.local.connect(()=>{},bytes)
  const original=await liftPlan(m,model,p,m.readExtra({}),'quad')
  assert.ok(original.candidates.length)
  const weak=await liftPlan(m,model,p,{...m.readExtra({}),backLimit:30},'custom')
  assert.equal(weak.rejected['背伸能力超限'],weak.total)
  const r=await liftPlan(m,model,p,{...m.readExtra({}),power:2},'quad')
  assert.ok(r.candidates.length)
  for(const c of r.candidates){
   const f=model.solve(c.pose,m.start,c.settings)
   assert.equal(f.simulation.recruitment.l.gain,1)
   assert.equal(f.simulation.recruitment.l.pull.adapted,false)
  }
  const blocked=await liftPlan(m,model,p,{...m.readExtra({}),gripLimit:400},'quad')
  assert.equal(blocked.status,'unknown')
  assert.equal(blocked.rejected['握力超限'],blocked.total)
  model.local.dispose()
 }
})
test('P4 · canceled plans cannot return stale results',async()=>{
 const ctl=new AbortController()
 ctl.abort()
 await assert.rejects(plan({pose:{},axes:[],signal:ctl.signal}),{name:'AbortError'})
})
