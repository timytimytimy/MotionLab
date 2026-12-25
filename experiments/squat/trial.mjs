import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {create} from '../../src/motions/squat/wasm/solver.js'
import init from '../../vendor/clarabel/clarabel.mjs'
const get=n=>gunzipSync(read('vendor/opensim/'+n+'.gz'))
await init({module_or_path:gunzipSync(read('vendor/clarabel/clarabel.wasm.gz'))})
const solver=await create(get('spine.osim').toString(),get('bench.osim').toString(),get('opensim.wasm'))
for(const rack of ['high','low'])for(const preload of [-15,0])for(const index of [0,20,40]){
 const pitch=rack==='high'?32.8742573307586:44.4138477009917
 const r=solver.trial({rack,pitch,preload,wall:.5,diaphragm:.5,floor:.5,index,share:.02})
 console.log(rack,preload,index,r.error||r.armError||r.gh,r.frame?.lumbar,r.frame?.thoracic,r.frame?.scapula,r.frame?.barMm,r.frame?.hand)
}
