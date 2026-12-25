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

test('Pull joins the floor and lockout with zero speed and acceleration',async()=>{
 const {pullProgress,preloadProgress,lockout}=await import('../src/families/deadlift/geometry.js')
 const start=pull.start
 assert.equal(pullProgress(start),0)
 assert.equal(pullProgress(lockout),1)
 for(const [t,dir] of [[start,1],[lockout,-1]]){
  const h=1e-5
  const delta=step=>Math.abs(pullProgress(t+dir*step)-pullProgress(t))
  // Cubic departure from rest. A clamped cosine gives a ratio of four.
  assert.ok(Math.abs(delta(2*h)/delta(h)-8)<.1)
 }
 const step=1e-4
 const before=u=>1-preloadProgress(1-u)
 assert.ok(Math.abs(before(2*step)/before(step)-8)<.01)
 let last=0
 for(let i=0;i<=1000;i++){
  const x=pullProgress(i/2000)
  assert.ok(x>=last&&x<=1)
  last=x
 }
})

for(const scene of ['base','posteriorTilt'])test('L4 • '+scene+' closes both hips at liftoff across contact grids',()=>{
 const p=parameters(pull,cases(pull.id).find(s=>s.id===scene))
 const history=new Map()
 for(const contactHz of [120,240]){
  const trial=recordTrial(pull,p,{},100,61,{},{retime:false,contactHz})
  assert.equal(trial.frames.at(-1).seconds,4)
  let compared=0
  for(const f of analyzeTrial(pull,trial,{level:4,joint:true})){
   if(f.seconds>.2+1e-9)break
   const {inverse:d,motor:b}=f.simulation
   assert.ok(!f.error&&b.unmet<=.1&&d.closure.balanced)
   const force=d.needs.at(-1).forceN[1]
   if(f.seconds<.16)assert.ok(Math.abs(force-981)<1e-4)
   const hips=b.ledger.filter(x=>x.axis.endsWith('.hip'))
   assert.equal(hips.length,2)
   for(const h of hips)assert.ok(Math.abs(h.error)<=.1)
   const key=Math.round(f.seconds*1e6)
   const values=[force,...hips.map(h=>h.target)]
   if(contactHz===120)history.set(key,values)
   else if(history.has(key)){
    compared++
    // Early foot and plate sharing still depends on activation history.
    values.forEach((v,i)=>{
     const tolerance=i===0 ? .02 : f.seconds<.12 ? 1 : .01
     assert.ok(Math.abs(v-history.get(key)[i])<tolerance,key+' '+i)
    })
   }
  }
  if(contactHz===240)assert.equal(compared,25)
 }
})

test('Cervical motion through the gaze limit has convergent inertial loads',()=>{
 const sample=hz=>{
  const t=recordTrial(pull,pull.makePreset('standard'),{},100,4*hz+1,{},{retime:false})
  t.frames=t.frames.filter(r=>r.seconds>=.60&&r.seconds<=.84)
  const rows=new Map()
  for(const f of analyzeTrial(pull,t,{level:2})){
   if(f.seconds<.63||f.seconds>.81)continue
   assert.ok(!f.error)
   const neck=f.simulation.inverse.needs.find(x=>x.id==='neck_01')
   rows.set(Math.round(f.seconds*240),[...neck.forceN,...neck.coupleNm])
  }
  return rows
 }
 const coarse=sample(120),fine=sample(240)
 assert.ok(coarse.size>20)
 for(const [tick,values] of coarse){
  const other=fine.get(tick)
  const force=Math.hypot(...values.slice(0,3).map((v,i)=>v-other[i]))
  const moment=Math.hypot(...values.slice(3).map((v,i)=>v-other[i+3]))
  assert.ok(force<.02&&moment<.001,tick+' '+force+' '+moment)
 }
})
