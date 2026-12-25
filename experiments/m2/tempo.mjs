import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const long={height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03}
const stress={height:1.68,kg:80,thigh:1.1,shin:.95,torso:.93,upper:.94,lower:.93,hip:1.08,shoulder:1.05}
for(const [id,p,n] of [['deadlift',long,10],['deadlift',stress,6],['sumo-deadlift',long,6]]){
 const motion=(await import('../../src/motions/'+id+'/index.js')).default
 const t=recordTrial(motion,motion.makePreset('legacy'),p,100,61,{},{retime:false})
 const rows=[...analyzeTrial(motion,t)]
 const failed=rows.filter(f=>f.error)
 console.log(id,p.kg,failed.map(f=>f.index),rows.filter(f=>f.simulation.motor?.unmet>.1).length)
 assert.equal(t.frames.at(-1).seconds,4)
 assert.equal(failed.length,n)
 assert.ok(failed.every(f=>f.issues.some(x=>x.code==='balance')))
}
