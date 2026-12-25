// External scale check (Wilke et al., 1999). No matching motion-capture
// record. Match mass, lifted load and level only. Keep the 100 kg control.
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import m from '../../src/motions/deadlift/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const load of [20,100])for(const lumbar of [0,16]){
 const p={...m.makePreset('standard'),lumbar}
 const trial=recordTrial(m,p,{kg:70},load,61)
 const frames=[...analyzeTrial(m,trial)]
 const fail=frames.filter(f=>f.error||f.outputs.reaction!=='experimental')
 if(fail.length){
  console.log({load,lumbar,invalid:fail.length,first:fail[0].error??fail[0].issues})
  continue
 }
 const lift=frames.slice(0,31).filter(f=>!f.simulation.inverse.plate?.forceN[1])
 const rows=lift.map(f=>{
  const d=f.simulation.motor.spine.discs[1]
  if(d.name!=='L4/L5')throw Error('wrong level')
  if(Math.abs(d.moment-d.muscle-d.passive-d.pressure-d.bearingNm-d.error)>1e-6)throw Error('section balance')
  return {i:f.index,actualLumbar:f.columnPose.flex?.lumbar??0,pressureMPa:d.stress.nucleus,
   N:d.compression,momentNm:d.moment,muscleNm:d.muscle,passiveNm:d.passive,
   pressureNm:d.pressure,preloadNm:d.tissues.disc,offsetMM:d.stress.centre.pressureMM,addedNm:d.bearingNm}
 })
 if(!rows.length)throw Error('no loaded interval')
 console.log({load,lumbar,first:rows[0],peak:rows.reduce((a,b)=>a.pressureMPa>b.pressureMPa?a:b)})
}
