import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {bearingSolve} from '../packages/engine/bearing.js'
import {recruit} from '../packages/optimizer-clarabel/recruit.js'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import pull from '../src/motions/deadlift/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
test('preload and additional moments consume the same compressive core',()=>{
 const run=(demand,N=1000,preload=0)=>bearingSolve(recruit,{
  E:[[0]],b:[demand/100],capacity:[1],fixed:[0],weights:[1],gradient:[0],
  bearings:[{axis:0,preload,core:.002,rows:[0],normal:[0],bias:N}]})
 for(const sign of [-1,1]){
  assert.ok(Math.abs(run(sign).offsets[0]-sign)<1e-6)
  assert.equal(run(sign,0),undefined)
  assert.equal(run(3*sign),undefined)
  assert.equal(run(sign,1000,1.5*sign),undefined)
  assert.ok(run(sign,1000,-1.5*sign))
 }
})
test('V90 input migrates, rib redistribution is internal and the disc budget closes',()=>{
 const t=structuredClone(recordTrial(pull,pull.makePreset('low'),{},100,61))
 t.spec.model=t.spec.environment.revision='studio-si/11'
 t.spec.solver='NE-Clarabel/11'
 let count=0
 for(const f of analyzeTrial(pull,t)){
  assert.ok(f.provenance.migrated&&!f.error)
  const b=f.simulation.motor
  assert.ok(b.unmet<.001)
  const discs=b.spine.discs
  if(!discs.some(d=>d.rib?.deltaDown!==undefined))continue
  count++
  let y=0,z=0,m=0
  for(const d of discs){
   assert.ok(Math.abs(d.discNm)<=d.compression*d.coreM+1e-5)
   assert.ok(Math.abs(d.moment-d.muscle-d.pressure-d.passive-d.bearingNm-d.error)<1e-6)
   if(!d.rib)continue
   const r=d.rib
   y+=r.deltaDown
   z+=r.deltaBack
   m+=r.deltaDown*r.z-r.deltaBack*r.y
  }
  assert.ok(Math.hypot(y,z,m)<1e-5)
 }
 assert.ok(count>0)
})
