import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import {demandTrace,compareTraces} from '../../src/simulation/demand.js'
import bench from '../../src/motions/bench/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
function run(params){
 const trial=recordTrial(bench,params,{},100)
 const trace=demandTrace(bench,trial,[...analyzeTrial(bench,trial)])
 console.log('grip cm, duration, partial',trial.gripM*100,trace.seconds,trace.partial)
 return trace
}
const base=bench.makePreset(bench.initial)
const a=run(base)
for(const grip of [72,64,56,48]){
 const b=run({...base,grip})
 for(const {id,before,after,lower,upper,direction} of compareTraces(a,b,10)){
  if(['l.shoulder','l.elbow','l.wrist'].includes(id))console.log(id,...[before.value,after.value,lower,upper].map(x=>x.toFixed(2)),direction)
 }
}
