import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {createTrialSession,analyzeTrial,recordTrial} from '../src/simulation/trial.js'
import {compareTraces,demandTrace} from '../src/simulation/demand.js'
import {solvePlan,solveLevels,levelCache} from '../packages/engine/index.js'
import pull from '../src/motions/deadlift/index.js'
import bench from '../src/motions/bench/index.js'
import hinge from '../src/motions/elbow-demo/index.js'

test('L1 needs no inverse backend and level ranges fail closed',()=>{
 const t=recordTrial(hinge,hinge.makePreset(hinge.initial),{},5,5)
 const a=[...analyzeTrial(hinge,t,{level:1})]
 assert.equal(a.length,5)
 assert.equal(a[0].outputs.net,'skipped')
 for(const level of [0,5,1.1,null,'3'])assert.throws(()=>solvePlan({level}))
 assert.throws(()=>solvePlan({joint:1}))
})
test('scheduler short circuits including warm promotions and aborted consumers',()=>{
 const cache=levelCache(),events=[]
 const log=(n,x)=>{events.push(n);return x}
 const run=level=>solveLevels(cache,solvePlan({level}),[1,2,3,4],1,{
  kinematics:()=>log(1,[{f:1}]),stencil:x=>x,inverse:()=>log(2,2),fixed:f=>({f}),
  recruit:()=>log(3,{f:3}),tissue:()=>log(4,4),output:f=>f
 })
 const it=run(4);it.next();it.return()
 for(const n of [1,2,3,4,1,3,4])assert.deepEqual([...run(n)],[n])
 assert.deepEqual(events,[1,2,3,4,1,2,3,4])
})
const wasm=()=>connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
test('five adapters share fixed and coupled checkpoints with identical motion and muscle targets',async()=>{
 wasm()
 for(const id of ['squat','bench','deadlift','sumo-deadlift','elbow-demo']){
  const m=(await import('../src/motions/'+id+'/index.js')).default
  const t=recordTrial(m,m.makePreset(m.initial),{},id==='elbow-demo'?5:100,7)
  const session=createTrialSession()
  const run=(level,joint=true)=>[...session.analyze(m,t,{level,joint})]
  const x=run(1),y=run(2),z=run(3,false),u=run(4,false),v=run(4),w=run(3)
  assert.deepEqual([x,y,z,u,v,w].map(a=>a[0].provenance.solve.reused),[0,1,2,3,2,3])
  assert.deepEqual(demandTrace(m,t,y).series,demandTrace(m,t,u).series)
  assert.deepEqual(demandTrace(m,t,w).series,demandTrace(m,t,v).series)
  assert.throws(()=>compareTraces(demandTrace(m,t,y),demandTrace(m,t,v),10))
  assert.ok(y.some(f=>!f.error))
  for(let i=0;i<y.length;i++){
   assert.deepEqual(x[i].joints,v[i].joints)
   assert.deepEqual(y[i].simulation.inverse,u[i].simulation.inverse)
   assert.deepEqual(z[i].simulation.motor?.forces,u[i].simulation.motor?.forces)
   assert.deepEqual(v[i].simulation.motor?.forces,w[i].simulation.motor?.forces)
   assert.equal(y[i].outputs.tension,'skipped')
   assert(!w[i].simulation.motor?.series&&!w[i].simulation.motor?.spine?.discs)
   if(!v[i].error)assert(v[i].simulation.motor.series)
  }
 }
})
test('session rejects stale, mutated, failed and oversized histories',()=>{
 wasm()
 const session=createTrialSession({maxFrames:7})
 const t=recordTrial(pull,pull.makePreset('standard'),{},100,7)
 const run=(level=4)=>[...session.analyze(pull,t,{level})]
 const first=run()
 first[0].joints.root.world[0]=1e6
 first[0].simulation.motor.forces[0]=1e6
 const replay=run()
 assert.equal(replay[0].provenance.solve.reused,4)
 assert.notEqual(replay[0].joints.root.world[0],1e6)
 assert.notEqual(replay[0].simulation.motor.forces[0],1e6)
 t.controls.pressurePa=6000
 const altered=run()
 assert.equal(altered[0].provenance.solve.reused,2)
 const cold=[...analyzeTrial(pull,t)]
 assert.deepEqual(altered.map(f=>f.simulation),cold.map(f=>f.simulation))
 t.frames[2].bar.position[0]+=1
 const bad=run()
 assert.equal(bad[0].provenance.solve.reused,0)
 assert(bad[2].error&&bad[3].outputs.history==='interrupted')
 t.frames[2].seconds=NaN
 assert.throws(()=>run())
 const big=recordTrial(bench,bench.makePreset(bench.initial),{},100,8)
 assert.equal([...session.analyze(bench,big,{level:1})][0].provenance.solve.cached,false)
 session.clear()
})
