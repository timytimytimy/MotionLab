import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {cases,parameters} from '../src/easy/scenarios.js'
import {trialFor} from '../src/easy/data.js'
import {compileHuman} from '../src/simulation/contract.js'
import {analyzeTrial,recordTrial} from '../src/simulation/trial.js'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import pull from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))

for(const m of [pull,sumo])test(m.id+' • bar acceleration converges without phase or force filtering',()=>{
 const model=m.createModel(compileHuman({}))
 try{
  for(const scene of cases(m.id)){
   const p=parameters(m,scene)
   function peak(n){
    let max=0,a,b
    for(let i=0;i<=n/2;i++){
     const g=model.resolve(p,i/n)
     const z=g.bar.z
     assert.ok(Math.abs(g.contact.drift??0)<1e-5)
     for(const {K,A} of Object.values(g.legs)){
      const u=Math.min(1,(g.bar.y-A.y)/(K.y-A.y))
      assert.ok(Math.hypot(z-K.z*u,Math.max(0,g.bar.y-K.y))>.037)
     }
     if(i>1)max=Math.max(max,Math.abs(z-2*a+b)*(n/m.duration)**2)
     b=a;a=z
    }
    return max
   }
   const coarse=peak(240),fine=peak(480)
   assert.ok(Math.abs(fine-coarse)<.02,scene.id+' '+coarse+' '+fine)
  }
 }finally{model.local.dispose()}
})

test('An infeasible hip cannot silently remove rib and disc support',()=>{
 const t=trialFor(pull,cases(pull.id).find(s=>s.id==='lowFar'))
 let gaps=0
 for(const f of analyzeTrial(pull,t)){
  const b=f.simulation.motor
  if(b.unmet>.1){
   gaps++
   for(const r of b.ledger)if(Math.abs(r.error)>.1)assert.ok(r.axis.endsWith('.hip'))
   assert.ok(b.spine.discs.some(d=>Math.abs(d.rib?.deltaDown??0)>1))
   for(const d of b.spine.discs)assert.ok(Math.abs(d.discNm)<=d.coreM*d.compression+1e-5)
   assert.ok(f.issues.some(x=>x.code==='moment-gap'))
  }
  if(f.seconds>.75)break
 }
 assert.ok(gaps>0)
})
test('Lockout retains the same rib load paths at constant bar position',()=>{
 const t=trialFor(pull,cases(pull.id).find(s=>s.id==='lumbar'))
 const loads=[]
 for(const f of analyzeTrial(pull,t)){
  if(f.t>.52)break
  if(f.t>=.48)loads.push(Math.max(...f.simulation.motor.spine.discs.map(d=>Math.abs(d.rib?.deltaDown??0))))
 }
 assert.equal(loads.length,3)
 assert.ok(Math.min(...loads)>0&&Math.max(...loads)-Math.min(...loads)<2)
})

for(const m of [pull,sumo])test(m.id+' • preload and sole patch share the same wrench across sample rates',()=>{
 const p=parameters(m,cases(m.id).find(s=>s.id==='rise'))
 function setup(contactHz){
  const t=recordTrial(m,p,{},100,61,{},{retime:false,contactHz})
  const rows=[]
  for(const f of analyzeTrial(m,t,{level:3,joint:true})){
   if(f.seconds>.15+1e-8)break
   const d=f.simulation.inverse
   assert.ok(d.residual.balanced&&d.grip.residual.balanced&&d.closure.balanced)
   assert.ok(d.plate.forceN[1]>=0&&d.plate.forceN[1]<=f.observations.plateN+1e-5)
   rows.push({time:f.seconds,plate:d.plate.forceN[1],back:f.simulation.motor.spine.names.find(n=>n.label==='竖脊肌').sum})
  }
  return rows
 }
 const a=setup(120),b=setup(240)
 assert.equal(a.length,19)
 for(const [i,v] of a.entries()){
  const w=b[2*i]
  assert.ok(Math.abs(v.time-w.time)<1e-10)
  assert.ok(Math.abs(v.plate-w.plate)<.011*981)
  assert.ok(Math.abs(v.back-w.back)<.02*w.back)
 }
})
