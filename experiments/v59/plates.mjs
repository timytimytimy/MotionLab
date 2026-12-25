import {readFileSync} from 'node:fs'
import {inertialLoads} from '../../src/simulation/wasm/inverse.js'
import {equilibrium} from '../../src/simulation/reactions.js'
import assert from 'node:assert/strict'
// Measured segment centers only. Moment of individual spin not observed.
// Compare X,Z moment-derived COP, not vertical free torque.
for(let trial=0;trial<3;trial++){
 const file=readFileSync(process.argv[2]+'/'+trial+'.bin')
 const d=new Float64Array(file.buffer,file.byteOffset,file.length/8)
 const masses=d.slice(0,21),n=(d.length-21)/69
 const row=i=>d.slice(21+i*69,21+(i+1)*69)
 const at=i=>Array.from(masses,(m,k)=>({m,name:k,I:[0,0,0],q:[0,0,0,1],pos:row(i).slice(k*3,k*3+3)}))
 for(const step of [1,20]){
  const err=[0,0,0,0,0]
  for(let i=101;i<n-101;i++){
   const ref=row(i).slice(63)
   const r=equilibrium(inertialLoads(at(i-step),at(i),at(i+step),step/250))
   const diff=r.forceN.map((v,j)=>v-ref[j])
   for(const j of [0,2])diff.push(1000*(r.momentNm[j]/r.forceN[1]-ref[3+j]/ref[1]))
   diff.forEach((v,j)=>err[j]+=v*v)
  }
  const rms=err.map(v=>Math.sqrt(v/(n-202)))
  console.log(trial,step,rms.map(x=>x.toFixed(2)).join(' '))
  assert.ok(rms[1]<.04*masses.reduce((a,b)=>a+b)*9.81)
 }
}
