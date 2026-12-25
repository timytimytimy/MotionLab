import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {compileHuman} from '../src/simulation/contract.js'
import {taskFor} from '../src/tasks/lifts.js'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {canMatch} from '../src/biomechanics/human/recruitment.js'
import {solveLeg} from '../src/families/lower-body/recruit.js'
import {compile,createSession} from '../packages/engine/index.js'
import {segments} from '../src/biomechanics/human/segments.js'
import squat from '../src/motions/squat/index.js'
import bench from '../src/motions/bench/index.js'
import pull from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import elbow from '../src/motions/elbow-demo/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
function hold(m,kg=100,profile={},controls={}){
 const t=recordTrial(m,m.makePreset(m.initial),profile,kg,9,controls)
 t.frames=[0,.05,.1].map(seconds=>({...structuredClone(t.frames[4]),seconds}))
 return t
}
const read=(m,t)=>[...analyzeTrial(m,t)]
const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-6,[x,y])
test('one immutable person, five declarations, consistent masses and renamed tasks',()=>{
 const profile={height:1.8,kg:97,power:2,thigh:1.05,torso:.96}
 const body=compileHuman(profile)
 assert.throws(()=>body.personal.mass.kg=80)
 let version
 for(const m of [squat,pull,sumo,bench,elbow]){
  const t=hold(m,m===elbow?5:130,profile)
  version??=t.spec.body
  assert.equal(t.spec.body,version)
  const f=read(m,t)[1]
  assert.equal(f.personal.mass.kg,97)
  assert.ok(f.simulation.motor)
  const alias={id:'anonymous',task:taskFor(m.id)}
  const other=read(alias,{...t,motionId:alias.id})[1]
  assert.equal(other.run,f.run)
  assert.deepEqual(other.simulation.motor.forces,f.simulation.motor.forces)
  if(m===elbow)continue
  const model=m.createModel(body)
  const pose=model.solve(m.makePreset(m.initial),.5,{massKg:130,muscles:false})
  near(pose.equipment.bar.massKg,130)
  near(pose.contact?.bodyKg??pose.simulation.support.bodyKg,97)
  near(segments(f,{grip:100*t.gripM}).reduce((a,p)=>a+p.m,0),227)
  near(f.simulation.inverse.contacts.reduce((a,c)=>a+c.forceN[1],0),227*9.81)
  model.local?.dispose()
 }
})
test('unilateral contacts, unattached shaft, preserved conflicting observations and broken history',()=>{
 for(const [m,modify,code] of [
  [squat,r=>{r.root[1]+=.3;r.bar.position[1]+=.3},'separation'],
  [squat,r=>{r.bar.position[1]+=.2},'unreachable'],
  [pull,r=>{r.plateN=250;r.plateMeasured=true},'unsupported-load'],
  [bench,r=>{r.root[1]-=.03;r.bar.position[1]-=.03},'penetration'],
  [sumo,r=>{r.root[0]+=.01;r.bar.position[0]+=.01},'slip']]){
  const t=hold(m)
  modify(t.frames[1])
  const copy=structuredClone(t),rows=read(m,t)
  assert.deepEqual(t,copy)
  assert.equal(rows[1].validity,'invalid')
  assert.ok(rows[1].issues.some(x=>x.code===code),code)
  assert.equal(rows[1].simulation.motor,undefined)
  assert.equal(rows[1].simulation.inverse.contacts,undefined)
  assert.ok(rows[2].issues.some(x=>x.code==='history-interrupted'))
 }
})
test('no automatic capacity scaling or moving the bar COM from hand effort',()=>{
 const p={arms:[[.05]],capacity:[100],passive:[0],demand:[25]}
 assert.equal(canMatch({power:3}),false)
 assert.equal(solveLeg(p).error,'capacity')
 const params={...bench.makePreset(bench.initial),effort:{capacity:100,side:'both',left:55,spread:0,muscle:'major'}}
 assert.throws(()=>recordTrial(bench,params,{},100,9),/左右分担/)
 assert.equal(bench.createModel().solve(params,.5,{muscles:false}).equipment.bar.centerOfMass,undefined)
 for(const m of [bench,pull,sumo]){
  const f=read(m,hold(m,130,{power:2}))[1]
  assert.ok(f.issues.some(x=>x.code==='grip-limit'))
  assert.equal(f.feasible,false)
  const g=read(m,hold(m,130,{power:2,gripN:800}))[1]
  assert.ok(!g.issues.some(x=>x.code==='grip-limit'))
  assert.notEqual(f.run,g.run)
 }
 const weak=read(squat,hold(squat,100,{},{region:'quad',limit:0,backLimit:0}))[1]
 assert.equal(weak.feasible,false)
 assert.ok(weak.issues.some(x=>x.code==='activation-floor'))
 assert.ok(weak.simulation.motor.ledger.flatMap(x=>x.terms).filter(t=>t.id==='l.vaslat').every(x=>Math.abs(x.active)<1e-6))
})
test('strict manifests, v1 unknown restrictions, same-id closure cannot adopt another snapshot',()=>{
 const t=hold(squat)
 const old={...t,schema:'motionlab.trial/1'}
 delete old.spec; delete old.controls
 assert.equal(read(squat,old)[1].validity,'partial')
 const copy=structuredClone(t)
 copy.spec.environment.friction=100
 assert.throws(()=>read(squat,copy),/声明/)
 const model=n=>compile({schema:'motionlab.body/1',id:'a'},{schema:'motionlab.task/1',id:'b',duration:1,pose:()=>({n}),loads:()=>({})})
 assert.throws(()=>createSession(model(2)).restore(createSession(model(1)).snapshot()))
})
