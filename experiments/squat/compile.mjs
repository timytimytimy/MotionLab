import {readFileSync as read,writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {create} from '../../src/motions/squat/wasm/solver.js'
import init from '../../vendor/clarabel/clarabel.mjs'
const get=n=>gunzipSync(read('vendor/opensim/'+n+'.gz'))
await init({module_or_path:gunzipSync(read('vendor/clarabel/clarabel.wasm.gz'))})
const solver=await create(get('spine.osim').toString(),get('bench.osim').toString(),get('opensim.wasm'))
for(const rack of ['high','low'])solver.arms({rack,pitch:25})
writeFileSync('src/motions/squat/wasm/basis.json',JSON.stringify(solver.coefficients())+'\n')
