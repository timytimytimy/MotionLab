import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import squat from '../../src/motions/squat/index.js'
import {geometry,measures} from '../../src/motions/squat/geometry.js'
import {staticSolver} from '../../src/simulation/wasm/static.js'
import {resolveLoads} from '../../src/simulation/kernel.js'
import {problem,solveLeg} from '../../src/families/lower-body/recruit.js'
const {rows,groups}=JSON.parse(readFileSync(0))
const model=squat.createModel(),solver=staticSolver()
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
model.local.connect(()=>{},bytes)
solver.connect(()=>{},bytes)
assert.equal(rows.length,66)
for(const [trial,bodyScale] of [['barOnly',0],['whole',1]]){
 let peak=0,residual=0,limited=0
 const samples=[]
 for(const row of rows){
  const p=squat.makePreset(row.key)
  const g=geometry(p,row.t,model.dimensions,{bodyScale})
  const f=model.solve(p,row.t)
  for(const [i,s] of ['l','r'].entries()){
   const b=row[trial][i],input=problem(resolveLoads(g.loads[s]),measures(g),g.toe,s)
   const r=solveLeg(input,{optimizer:solver.solve},s)
   assert.equal(r.engine,'Clarabel WASM')
   if(bodyScale){
    assert.deepEqual(f.simulation.recruitment[s].sums.slice(0,groups.length),r.sums)
    assert.deepEqual(model.muscleAt(p,row.t,s).sums,f.simulation.recruitment[s].sums)
   }
   peak=Math.max(peak,Math.abs(b.force-g.loads[s].contacts[0].forceN[1]),Math.abs(b.z-g.legs[s].cop.z),
    ...b.tau.map((v,j)=>Math.abs(v-input.demand[j])))
   residual=Math.max(residual,r.residualNm)
   if(b.limited)limited++
   const error=b.sums.reduce((n,v,j)=>n+Math.abs(r.sums[j]-v),0)/b.sums.reduce((n,v)=>n+v,0)
   samples.push({key:row.key,t:row.t,s,error})
   if(row.t===.5&&row.key==='high')console.log(trial,s,r.sums.map(v=>+v.toFixed(1)),r.gain)
  }
 }
 const mean=samples.reduce((a,b)=>a+b.error,0)/samples.length
 const worst=samples.sort((a,b)=>b.error-a.error)[0]
 console.log({trial,peak,residual,limited,n:samples.length,mean,worst})
 assert.ok(peak<1e-7&&residual<1e-5&&mean<.02&&worst.error<.05)
}
// Specific passive/active and loading checks independent of aggregate errors.
for(const key of ['high','low']){
 const row=rows.find(r=>r.key===key&&r.t===.5)
 const a=row.barOnly[0],b=row.whole[0]
 assert.ok(b.force>a.force&&b.z<a.z)
 for(const i of [0,2])assert.ok(b.tau[i]<a.tau[i]&&a.tau[i]<0)
 for(const id of ['quad','glute']){
  const i=groups.findIndex(g=>g.id===id)
  assert.ok(b.sums[i]>a.sums[i])
 }
 const leg=model.solve(squat.makePreset(key),.5).simulation.recruitment.l
 for(const id of ['sole','calf']){
  const group=groups.find(g=>g.id===id)
  console.log(key,id,'passive N',group.indices.reduce((n,i)=>n+leg.passive[i],0))
 }
}
