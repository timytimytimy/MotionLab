import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import m from '../../src/motions/squat/index.js'
import e from '../../src/motions/elbow-demo/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const motion of [m,e]){
 const t=recordTrial(motion,motion.makePreset(motion.initial),{},motion===e?5:100)
 console.log(JSON.stringify(analyzeTrial(motion,t).next().value.simulation.motor.state.ids))
}
