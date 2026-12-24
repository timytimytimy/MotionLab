import assert from 'node:assert/strict'
import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {solveColumn} from '../../src/simulation/column.js'
import poses from '../sections/v54.json' with {type:'json'}
const native=JSON.parse(read(0))
let force=0,moment=0
for(const [j,{id,L,T}] of poses.entries()){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 const model=m.createModel(),p={...m.makePreset('standard'),lumbar:L,thoracic:T}
 model.local.connect(()=>{},gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
 const g=model.geometry(p,.04)
 const r=solveColumn(g,12,model.local)
 console.log(id,L,T,r.engine,r.residual,r.all[1].compression,r.all[1].shear)
 assert.equal(r.engine,'Clarabel WASM')
 assert.ok(!r.scaled&&!r.unbalanced)
 for(const [i,x] of r.all.entries()){
  const a=native[j]
  force=Math.max(force,Math.abs(x.compression-a.comp[i]),Math.abs(x.shear-a.shear[i]))
  moment=Math.max(moment,Math.abs(x.moment-a.moments[i]))
  assert.ok(Math.abs(x.residualNm)<1e-5&&x.residualN<1e-5)
 }
}
console.log({force,moment})
assert.ok(force<20&&moment<.3)
