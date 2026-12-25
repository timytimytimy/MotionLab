import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import test from 'node:test'
import assert from 'node:assert/strict'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {upperStrength} from '../src/biomechanics/human/strength.js'
import {backReference,spinalScale} from '../src/biomechanics/human/axial.js'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {controls,compileHuman,workerMotion} from '../src/simulation/contract.js'
import {staticSeed} from '../src/simulation/forward.js'
import {patchHistory} from '../packages/engine/contact-state.js'
import {tendonState} from '../src/biomechanics/human/series-report.js'
import {capacityReport} from '../packages/engine/capacity.js'
import squat from '../src/motions/squat/index.js'
import deadlift from '../src/motions/deadlift/index.js'
import demo from '../src/motions/elbow-demo/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-6,[x,y])
test('no historical gain and independent measured families',()=>{
 const person=compileHuman({}).personal
 assert.throws(()=>controls({capacityMode:'v70'}))
 assert.throws(()=>controls({elbowMVC:-5}))
 const o=controls({elbowMVC:45,tricepsMVC:80,wristMVC:18,shoulderMVC:74,backMVC:220})
 const u=upperStrength(person,o)
 near(u.arm('biceps_brachii_long')*u.flex,45)
 near(u.arm('triceps_long')*u.ext,80)
 near(u.arm(Object.keys(u.shoulder.contributors)[0])*u.shoulder.Nm,74)
 assert.ok(u.hand>0)
 const scale=Array.from({length:100},(_,j)=>spinalScale(j,{...o,power:1},1,1))
 near(Math.min(...scale)*backReference,220)
 assert.equal(Math.max(...scale),1)
})
test('heel to toe unloading, zero normal and excessive tangential reaction',()=>{
 const point=(z,y,x=0)=>({id:'sole',point:[0,0,z],forceN:[x,y,0]})
 const a=patchHistory([point(0,100),point(.2,300)],null,.5)
 near(a.sole.cop[2],.15)
 const b=patchHistory([point(0,0)],a,.5)
 assert.equal(b.sole.cop,null);assert.equal(b.sole.change,'unload')
 assert.equal(patchHistory([point(0,1,1)],b,.5).sole.state,'invalid')
 assert.equal(patchHistory([point(0,200,100)],b,.5).sole.state,'friction-boundary')
})
test('one-axis envelope and strain energy are signed and bounded',()=>{
 const [v]=capacityReport({axes:['x'],ids:['a','b'],arms:[[.1],[-.2]],caps:[100,200],passive:[10,5],target:[15]},{error:[5]})
 near(v.max,10);near(v.min,-40);near(v.gap,5)
 near(tendonState(0,200,.2).joules,0)
 const a=tendonState(80,200,.2),b=tendonState(120,200,.2)
 assert.ok(a.joules>0&&b.joules>a.joules&&b.extension>a.extension)
 assert.equal(tendonState(-10,200,.2),null)
})
test('shared paths have one actuator and leave overload visible',()=>{
 const t=recordTrial(deadlift,deadlift.makePreset(deadlift.initial),{},100,61,{backLimit:50})
 const seed=staticSeed(deadlift,t,8)
 assert.ok(seed.unmet>1)
 for(const id of ['l.psoas','l.latissimus_dorsi']){
  assert.equal(seed.paths.filter(x=>x.id===id).length,1)
  assert.ok(seed.axes.filter(x=>x.terms.some(v=>v.id===id)).length>=2)
 }
 assert.ok(seed.xml.includes('freejoint'))
})
test('same declared task under unseen id, static seed has no future input',()=>{
 for(const m of [squat,demo]){
  const t=recordTrial(m,m.makePreset(m.initial),{},m===demo?5:50)
  const {motionId,task}=structuredClone(workerMotion({...m,id:'new-motion'}))
  const f=analyzeTrial(m,t).next().value
  const g=analyzeTrial({id:motionId,task},{...t,motionId}).next().value
  assert.deepEqual(f.simulation.motor.forces,g.simulation.motor.forces)
  assert.ok(g.feasible)
  const x=staticSeed(m,t,30)
  assert.deepEqual(x,staticSeed(m,{...t,frames:[t.frames[30]]},0))
  assert.ok(x.unmet<.1)
 }
})
