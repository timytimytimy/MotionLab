import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import conv from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import {tissue,stress} from '../src/simulation/column.js'
import {encode,decode} from '../src/core/motion.js'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
const near=(a,b,tol=.00001)=>assert.ok(Math.abs(a-b)<tol,a+' vs '+b)
test('posterior tangent and regional stress integrate to applied loads',()=>{
 for(let i=0;i<17;i++){
  const a=tissue(i,24,18),b=tissue(i,24+.00005,18+.00012)
  near((b.passive-a.passive)*1e5*180/Math.PI,a.tangent,.02)
  near(a.ligament+a.muscle+a.fascia+a.disc,a.passive)
  const r=stress(i,8000,a.disc)
  near((r.front+r.rear)*r.area/2,8000)
  assert.ok(r.front>r.rear)
  near(tissue(i,0,0).passive,0)
 }
})
for(const m of [conv,sumo])test(m.id+' · 17 cuts, load, bracing and history-dependent flexion',()=>{
 const a=m.createModel(),p=m.makePreset('standard')
 a.local.connect(()=>{},bytes)
 const o=m.readExtra({recruitment:{column:true,kg:180,collapse:true,gripLimit:1000,power:1.8}})
 assert.deepEqual(decode(m,encode(m,p,.2,{recruitment:o})).extra,o)
 const run=(t,opt=o)=>a.solve(p,t,opt)
 const pull=f=>f.simulation.recruitment.l.pull
 const early=run(.04),peak=run(.2),after=run(.8)
 assert.ok(peak.bending&&pull(peak).lumbarDeg>5)
 assert.ok(pull(peak).event.fatigue>pull(early).event.fatigue)
 assert.ok(pull(peak).air.pressure<pull(early).air.pressure)
 near(pull(peak).hand,180*9.81/2)
 assert.ok(pull(after).lumbarDeg<1)
 near(pull(peak).lumbarDeg,pull(run(.2)).lumbarDeg)
 assert.ok(pull(peak).event.hipDelta>0)
 assert.equal(pull(run(.2,{...o,compensate:false})).event.hipDelta,0)
 const ref=pull(run(.2,{...o,collapse:false}))
 assert.equal(ref.lumbarDeg,0)
 const weak=pull(run(.04,{column:true,pressure:6})),strong=pull(run(.04,{column:true,pressure:16}))
 assert.ok(strong.all[1].pressureK>weak.all[1].pressureK)
 assert.ok(strong.all[1].pressure>weak.all[1].pressure)
 for(const f of [early,peak,after]){
  const k=pull(f)
  assert.equal(k.all.length,17)
  assert.equal(k.engine,'Clarabel WASM')
  for(const d of k.all){
   near(d.residualNm,0)
   near(d.residualN,0)
   near(d.muscleMoments.reduce((x,y)=>x+y)+d.pressure+d.passive,d.moment)
  }
  near(k.all[1].compression,f.discs[1].compression)
 }
 assert.throws(()=>m.readExtra({recruitment:{...o,kg:500}}))
})
