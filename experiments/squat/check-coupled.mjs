import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {create} from '../../src/motions/squat/wasm/solver.js'
import init from '../../vendor/clarabel/clarabel.mjs'
const get=n=>gunzipSync(read('vendor/opensim/'+n+'.gz'))
await init({module_or_path:gunzipSync(read('vendor/clarabel/clarabel.wasm.gz'))})
const solver=await create(get('spine.osim').toString(),get('bench.osim').toString(),get('opensim.wasm'))
import assert from 'node:assert/strict'
import {advance} from '../../src/motions/squat/wasm/coupling.js'
const cases=JSON.parse(read(new URL('coupled.json',import.meta.url)))
let err=Array(7).fill(0),shoulder=0,step=0,cached=0
for(const {rows,...p} of cases){
 const core=solver.coupled(p).core
 const half=advance(p,core,.001)
 for(const index of [0,40]){
  const trial=solver.trial({...p,index})
  assert.ok(trial.arm,trial.armError)
  if(!index){
   const f=trial.frame
   const staticArm=solver.arms({...p,hand:f.hand,patch:f.back*p.share/2})
   cached=Math.max(cached,...staticArm.y.map((y,i)=>Math.abs(y-trial.arm[i])))
   for(const [i,r] of trial.rows.entries()){
    const data=[r.lumbar,r.thoracic,r.scapula,r.barMm,r.pressure,r.hand,r.back]
    err=err.map((e,j)=>Math.max(e,Math.abs(data[j]-rows[i][j])))
    step=Math.max(step,Math.abs(r.barMm-half[i].barMm))
    assert.ok(Math.abs(r.volumeError)<1e-12&&Math.abs(r.contactError)<1e-9)
   }
  }
  shoulder=Math.max(shoulder,...trial.arm.map((v,j)=>Math.abs(v-rows[index][j+7])))
 }
}
console.log({n:cases.length,err,shoulder,step,cached})
assert.ok(cases.length===6&&Math.max(...err)<.001&&step<.001&&shoulder<1&&cached<.05)
