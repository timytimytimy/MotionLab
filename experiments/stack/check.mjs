import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import assert from 'node:assert/strict'
import squat from '../../src/motions/squat/index.js'
import dead from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
import {cavity} from '../../src/simulation/spine.js'
import {chamberState} from '../../src/simulation/stack.js'
const {poses,tests}=JSON.parse(read(0,'utf8'))
assert.equal(poses.length,404)
const models=[squat,dead,sumo].map(m=>{
 const model=m.createModel()
 model.local.connect(()=>{},gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
 return {model,m}
})
let err=0,shoulder=0,gas=0
for(const r of poses){
 const {model,m}=models.find(x=>x.m.id===r.id)
 const f=model.solve(m.makePreset(r.preset),r.t,{coupling:m.display.defaultCoupling})
 for(let i=1;i<=5;i++){
  const [,y,z]=f.joints['spine_0'+i].world
  const e=Math.hypot(y-r.hip[1]-r.positions[i][0],z-r.hip[2]-r.positions[i][1])
  err=Math.max(err,e)
  if(i===5)shoulder=Math.max(shoulder,e)
 }
 const a=f.simulation.recruitment.l
 if(a.link||a.pull)assert.ok(chamberState(a,{}).drives.every(Number.isFinite))
}
for(const t of tests){
 const [wall,diaphragm,floor]=t.u
 const state=chamberState({link:{air:cavity({wall,diaphragm,floor})}},{})
 gas=Math.max(gas,Math.abs(state.pressure-t.pressure))
 assert.ok(state.travel.every((x,j)=>Math.abs(x-t.travel[j])<1e-7))
}
console.log({err,shoulder,gas})
assert.ok(err<.0001&&shoulder<1e-7&&gas<.001)
