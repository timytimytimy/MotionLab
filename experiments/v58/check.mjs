import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {solveColumn} from '../../src/simulation/column.js'
import assert from 'node:assert/strict'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
for(const id of ['deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 const a=m.createModel(),p=m.makePreset('standard')
 a.local.connect(()=>{},bytes)
 const base={column:true,kg:180,collapse:true,power:1.8,gripLimit:1000}
 for(const spread of [.085,.105,.125]){
  const run=(o,t)=>{
   const g=a.resolve(p,t,o)
   return solveColumn({...g,spread},g.event.pressure,a.local,1.8*(1-g.event.fatigue))
  }
  const peak=run(base,.2),ref=run({...base,loss:0},.2),top=run(base,.5)
  console.log(id,spread,top.minPower,peak.all[1].compression-ref.all[1].compression)
 }
 let n=0,warn=0,max=0
 for(const kg of [60,180,250])for(const loss of [0,65,95])for(const initial of [0,60]){
  for(const t of [.04,.14,.2,.24,.3,.4,.5,.9]){
   const f=a.solve(p,t,{...base,kg,loss,initial}),k=f.simulation.recruitment.l.pull
   assert.ok(f.simulation.loadPath.residual.balanced)
   assert.ok(k.all.every(d=>Number.isFinite(d.compression+d.shear+d.stress.front+d.stress.rear)))
   if(k.unbalanced||k.minPower==null)warn++
   else {assert.ok(k.residual<1e-5);max=Math.max(max,k.residual)}
   n++
  }
 }
 console.log(id,{n,warn,max})
}
