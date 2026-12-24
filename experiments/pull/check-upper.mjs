import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const rows=JSON.parse(readFileSync(process.argv[2]))
assert.equal(rows.length,112)
for(const m of [conv,sumo]){
 const model=m.createModel(),err=[],times=[],switches=[]
 const start=performance.now()
 model.local.connect(()=>{},gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
 model.solve(m.makePreset('standard'),.04)
 const first=performance.now()-start
 let worst={},fallback=0,miss=0,maxNm=0
 for(const {id,p,t,ref,key} of rows.filter(r=>r.id===m.id)){
  const {pull:k}=model.muscleAt(p,t,'r')
  assert.ok(Math.abs(k.hand-ref.hand)<1e-6&&Math.abs(k.lumbar-ref.net)<1e-6)
  assert.ok(k.forces.every((v,i)=>Math.abs(v-ref.core[i])<1e-5))
  assert.ok(k.wr.y.every((v,i)=>Math.abs(v-ref.wrist[i])<.05))
  const e=ref.raw.reduce((sum,v,i)=>sum+Math.abs(v-k.r.y[i]),0)/ref.raw.reduce((s,v)=>s+v,0)
  if(e>(worst.e??0))worst={e,key,t}
  err.push(e)
 }
 for(const key of m.menu[0].ids.filter(k=>k!=='custom')){
  const p=m.makePreset(key)
  for(let i=0;i<=240;i++){
   const now=performance.now(),frame=model.solve(p,i/240)
   const ms=performance.now()-now
   times.push(ms)
   if(!i)switches.push(ms)
   for(const side of ['l','r']){
    const leg=frame.simulation.recruitment[side],{r,wr,axial}=leg.pull
    if(!leg.upperForces.every(Number.isFinite)||axial<-.00001)miss++
    if(!r.engine||!wr.engine)fallback++
    maxNm=Math.max(maxNm,r.residualNm,wr.residualNm)
   }
  }
 }
 console.log(m.id,{first,mean:err.reduce((a,b)=>a+b)/err.length,worst,miss,fallback,maxNm,p95:times.sort((a,b)=>a-b)[Math.floor(times.length*.95)],switchMax:Math.max(...switches)})
 assert.ok(worst.e<.01)
 assert.equal(miss,0)
 assert.equal(fallback,0)
 assert.ok(maxNm<1e-5)
}
