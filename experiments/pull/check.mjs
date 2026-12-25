import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
import {groups} from '../../src/families/lower-body/recruit.js'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const rows=JSON.parse(readFileSync(process.argv[2]))
assert.equal(rows.length,154)
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
for(const motion of [conv,sumo]){
 const model=motion.createModel()
 model.local.connect(()=>{},bytes)
 const samples=[],elapsed=[]
 let fallback=0,maxDelta=0,maxResidual=0
 for(const {id,p,t,ref,key} of rows.filter(r=>r.id===motion.id)){
  const f=model.solve(p,t)
  for(const [j,s] of ['l','r'].entries()){
   const b=ref[j],r=f.simulation.recruitment[s],m=f.metrics[s]
   if(!r.engine)fallback++
   assert.ok(r.sums&&r.limited.length===0)
   maxResidual=Math.max(maxResidual,r.residualNm)
   const grf=f.support[s].contacts[0]
   const actual=[...m.q,...m.demand,...grf.point,...grf.forceN,f.contact.plateN]
   const expected=[...b.q,...b.tau,...b.cop,...b.grf,b.plateN]
   maxDelta=Math.max(maxDelta,...actual.map((v,i)=>Math.abs(v-expected[i])))
   const target=groups.map(g=>g.indices.reduce((sum,i)=>sum+b.y[i],0))
   const error=target.reduce((sum,v,i)=>sum+Math.abs(v-r.sums[i]),0)/target.reduce((sum,v)=>sum+v,0)
   samples.push({key,t,s,error})
   if(t===.04)assert.ok(m.kneeExtension>0&&r.sums[1]>0)
  }
 }
 for(const key of motion.menu[0].ids.filter(k=>k!=='custom')){
  const p=motion.makePreset(key)
  for(let i=0;i<241;i++){
   const start=performance.now(),f=model.solve(p,i/240)
   elapsed.push(performance.now()-start)
   for(const s of ['l','r']){
    const r=f.simulation.recruitment[s]
    assert.ok(r.sums?.every(Number.isFinite)&&!r.limited.length)
    assert.deepEqual(model.muscleAt(p,i/240,s).sums,r.sums)
   }
  }
 }
 elapsed.sort((a,b)=>a-b)
 const worst=samples.sort((a,b)=>b.error-a.error)[0]
 const mean=samples.reduce((n,r)=>n+r.error,0)/samples.length
 console.log(motion.id,{n:samples.length,mean,worst,maxDelta,maxResidual,fallback,p95:elapsed[Math.floor(.95*elapsed.length)]})
 assert.ok(maxDelta<1e-7&&maxResidual<1e-5&&!fallback)
 assert.ok(mean<.02&&worst.error<.05)
}
