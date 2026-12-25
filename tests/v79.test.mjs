import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {materialGirdle} from '../src/biomechanics/human/section-load.js'
import {recruit} from '../packages/optimizer-clarabel/recruit.js'
import {explainCapacity} from '../packages/engine/feasibility.js'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {compileTrial} from '../src/simulation/contract.js'
import pull from '../src/motions/deadlift/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-7,x+' vs '+y)
test('rib cuts conserve the full sagittal wrench and commute with change of basis',()=>{
 const cuts=Array.from({length:17},(_,j)=>[.03*Math.sin(j/4),j*.024])
 const rotate=([x,y])=>[-y,x],s=[.11,.34]
 const a=materialGirdle(cuts,s,891,152,23,.95)
 const b=materialGirdle(cuts.map(rotate),rotate(s),152,-891,23,.95)
 near(a[5].force,891);near(a[5].shear,152);near(a[5].couple,23)
 for(const [i,r] of a.entries()){
  near(r.force,-b[i].shear);near(r.shear,b[i].force);near(r.couple,b[i].couple)
 }
})
test('one actuator cannot independently satisfy incompatible limb and trunk demands',()=>{
 const ledger=['hip','trunk'].map((axis,i)=>({axis,target:2+i,terms:[{id:'p',arm:1}]}))
 const b={ledger,bounds:[],state:{ids:['p']},actuators:{passive:[1],caps:[3],range:{min:[1],span:[.2]}}}
 const explain=()=>explainCapacity(b,recruit,k=>k==='trunk')
 assert.equal(explain().cause,'cross')
 ledger[1].target=2
 assert.deepEqual(explain(),{cause:'dynamic',dynamicPossible:false,outside:[]})
 b.actuators.range.span=[2]
 assert.equal(explain().dynamicPossible,true)
})
test('V78 input preserves strength controls and rejects historical path gains',()=>{
 const t=structuredClone(recordTrial(pull,pull.makePreset('standard'),{},100,9,{capacityMode:'reference'}))
 t.spec.model=t.spec.environment.revision='studio-si/5'
 t.spec.solver='NE-Clarabel/5'
 assert.equal(compileTrial(pull,t).policy.capacityMode,'reference')
 t.spec.environment.pathScale=2.5
 assert.throws(()=>compileTrial(pull,t))
})
test('pressure work closes at lockout without hiding bilateral deficits at lift-off',()=>{
 const t=recordTrial(pull,pull.makePreset('standard'),{},100,61)
 const it=analyzeTrial(pull,t)
 for(let j=0;j<=30;j++){
  const b=it.next().value.simulation.motor
  if(j===8){
   assert.deepEqual(b.diagnosis.outside,['l.hip','r.hip'])
   assert.equal(b.diagnosis.cause,'both')
  }
  if(j===30){
   assert.ok(b.unmet<.1)
   assert.equal(b.spine.discs.length,17)
   assert.equal(b.state.ids.length,357)
   for(const side of ['l','r'])assert.ok(b.state.ids.includes(side+'.pectoralis_major_abdominal'))
   const w=b.spine.wall
   near(w.target,12000*2*Math.PI*.01*.3303)
   near(w.actual,w.target)
   assert.ok(b.spine.names.find(g=>g.id==='transversus_abdominis').sum>0)
  }
 }
})
