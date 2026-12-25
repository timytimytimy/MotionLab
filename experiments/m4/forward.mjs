import {staticSeed,perturb} from '../../src/simulation/forward.js'
import {recordTrial} from '../../src/simulation/trial.js'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {gunzipSync} from 'node:zlib'
import {readFileSync,writeFileSync} from 'node:fs'
import init from '@mujoco/mujoco'
import assert from 'node:assert/strict'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const mj=await init()
for(const id of ['squat','bench','deadlift','sumo-deadlift','elbow-demo']){
 const motion=(await import('../../src/motions/'+id+'/index.js')).default
 const t=recordTrial(motion,motion.makePreset(motion.initial),{},id==='elbow-demo'?5:100)
 const i=motion.task.plateSupport?8:30
 const seed=staticSeed(motion,t,i)
 const trace=[]
 const hold=perturb(mj,seed,0),rows=perturb(mj,seed,.6,true,(a,r)=>trace.push([a,r])),free=perturb(mj,seed,.6,false)
 assert.deepEqual(hold.slice(0,5),rows.slice(0,5))
 assert.ok(rows.every(r=>Number.isFinite(r.force+r.max+r.peak)))
 const brief=r=>[...r.delta.map(v=>Math.round(v*1000)),Math.round(r.max*57.3),Math.round(r.peak),r.released,Math.round(r.force)]
 console.log(id,seed.unmet.toFixed(2),[hold,rows,free].map(r=>brief(r.at(-1))))
 if(process.argv[2])writeFileSync(process.argv[2]+'/'+id+'.json',JSON.stringify({seed,trace,rows}))
}
