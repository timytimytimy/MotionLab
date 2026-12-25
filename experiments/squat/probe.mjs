import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {create} from '../../src/motions/squat/wasm/solver.js'
import init from '../../vendor/clarabel/clarabel.mjs'
const get=n=>gunzipSync(read('vendor/opensim/'+n+'.gz'))
await init({module_or_path:gunzipSync(read('vendor/clarabel/clarabel.wasm.gz'))})
const solver=await create(get('spine.osim').toString(),get('bench.osim').toString(),get('opensim.wasm'))
for(const rack of ['high','low']){
 const pitch=rack==='high'?32.8742573307586:44.4138477009917
 console.time(rack);console.log(solver.trunk({rack,pitch}));console.timeEnd(rack)
 const r=solver.arms({rack,pitch});console.log(r.error,r.y?.slice(0,6),r.reactionN)
}
