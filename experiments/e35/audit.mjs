import {connectInverse} from '../../src/simulation/inverse.js'
import {sequence} from '../../src/simulation/motor-cycle.js'
import {appendFileSync,readFileSync} from 'node:fs'
import {strict as assert} from 'node:assert'
import {gunzipSync} from 'node:zlib'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const id of ['bench','squat','deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default,a=m.createModel(),p=m.makePreset(m.initial)
 const o=id.includes('deadlift')?{kg:180,power:1.8,gripLimit:1000}:{}
 for(const event of [true,false]){
  const errors=new Map(),counts=[]
  for(const unified of [false,true]){
   let i=0,ok=0,worst=0
   const audit=problem=>{
    if(process.env.MATRICES&&unified&&[0,15,20,50,54,55,74,95,99,100].includes(i))
     appendFileSync(process.env.MATRICES,JSON.stringify({id,i,event,...problem})+'\n')
   }
   for(const f of sequence(a,id,p,{...o,unified,audit},event)){
    const b=f.simulation.motor
    assert(f.simulation.inverse.closure.balanced)
    if(unified){
     assert.equal(b.ledger.length,37)
     assert.equal(b.state.ids.length,b.forces.length)
     for(const r of b.ledger){
      assert(Math.abs(r.terms.reduce((s,x)=>s+x.active+x.passive,r.error)-r.target)<1e-7)
     }
     for(const d of b.spine.discs)assert(Math.abs(d.moment-d.pressure-d.passive-d.muscle-d.error)<1e-7)
    }
    if(b.unmet<=.1)ok++
    else if(!unified){
     const record=(key,v)=>{
      if(Math.abs(v)<=.1)return
      if(!errors.has(key))errors.set(key,[])
      errors.get(key).push([i,+v.toFixed(4)])
     }
     for(const d of b.spine.discs)record(d.name,d.error)
     for(const s of ['l','r']){
      for(const [k,v] of Object.entries(b[s].deficits))if(k!=='arm')record(s+'.'+k,v)
      b[s].armError.forEach((v,j)=>record(s+'.'+['X','Y','Z','elbow'][j],v))
     }
    }
    worst=Math.max(worst,b.unmet)
    i++
   }
   assert.equal(i,101)
   counts.push([ok,+worst.toFixed(3)])
  }
  assert.equal(counts[0][0],({squat:event?62:76,bench:event?94:101,deadlift:101,'sumo-deadlift':99})[id])
  assert.equal(counts[0][0],counts[1][0])
  console.log(id,event,JSON.stringify(counts),JSON.stringify(Object.fromEntries(errors)))
 }
}
