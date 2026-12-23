// Canonical bottom-to-lockout path for the symmetric quasi-static bench.
// Frame geometry and inverse-kinematics conversion stay with the motion.
import {createInterface} from 'node:readline'
import {queries} from '../../src/motions/bench/solve-queries.js'
import {makePreset} from '../../src/motions/bench/presets.js'
for await(const line of createInterface({input:process.stdin})){
  try{
    const {parameters,preset,steps,frame}=JSON.parse(line)
    const p=preset?makePreset(preset):parameters
    console.log(JSON.stringify({parameters:p,...queries(p,steps,frame)}))
  }catch(e){console.log(JSON.stringify({error:e.message}))}
}
