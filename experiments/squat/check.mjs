import basis from '../../src/motions/squat/wasm/basis.json' with {type:'json'}
import assert from 'node:assert/strict'
import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {create} from '../../src/motions/squat/wasm/solver.js'
import init from '../../vendor/clarabel/clarabel.mjs'
import spec from '../../src/motions/bench/wasm/model.json' with {type:'json'}
const get=n=>gunzipSync(read('vendor/opensim/'+n+'.gz'))
await init({module_or_path:gunzipSync(read('vendor/clarabel/clarabel.wasm.gz'))})
const solver=await create(get('spine.osim').toString(),get('bench.osim').toString(),get('opensim.wasm'))
function rows(name){
 const [h,...lines]=read(new URL(name+'.csv',import.meta.url),'utf8').trim().split(/\r?\n/)
 return lines.map(line=>Object.fromEntries(line.split(',').map((x,i)=>[h.split(',')[i],i?+x:x])))
}
let spine=0,arm=0,gh=0,drive=0,live=0
const core=[...rows('path'),...rows('edge')],arms=[...rows('shoulder'),...rows('extra')]
for(const r of core){
 const b=solver.trunk({...r,pressure:r.p,ab:undefined})
 drive=Math.max(drive,Math.abs(b.drive-r.drive))
 for(const [k,v] of Object.entries(b.forces))spine=Math.max(spine,Math.abs(2*v-r[k]))
}
for(const r of arms){
 const p={...r,hand:r.load},a=solver.arms(p)
 assert.ok(a.y,JSON.stringify([p.rack,p.i,p.hand,a.error]))
 gh=Math.max(gh,Math.abs(a.reactionN-r.GH))
 if(r.i===50){
  const direct=solver.arms(p,true)
  live=Math.max(live,...direct.y.map((y,i)=>Math.abs(y-a.y[i])))
 }
 arm=Math.max(arm,...a.y.map((v,i)=>Math.abs(v-r[spec.muscles[i]])))
}
assert.deepEqual(solver.coefficients(),basis,'Regenerate via node experiments/squat/compile.mjs')
console.log({core:core.length,arms:arms.length,spine,drive,arm,gh,live})
assert.ok(core.length===80&&arms.length===72&&spine<.001&&drive<1e-6&&arm<.05&&gh<.05&&live<.05)
