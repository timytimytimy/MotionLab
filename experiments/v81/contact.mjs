// Compare the initial presets to the V80 full replay captured by v79/record.
// This measures a modelling choice, separate from the regression comparison.
import {gunzipSync} from 'node:zlib'
import {createReadStream,readFileSync} from 'node:fs'
import {createInterface} from 'node:readline'
import assert from 'node:assert/strict'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const cases=new Map()
for(const id of ['squat','bench','deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 const t=recordTrial(m,m.makePreset(m.initial),{},100)
 const rows=[...analyzeTrial(m,t,{level:2})]
 const upper=m.task?.supine||id==='bench'
 const joint=upper?'upper_arm_l':'thigh_l'
 const moment=d=>upper?Math.hypot(...d[joint].momentNm):Math.abs(d[joint].momentNm[0])
 cases.set(id,{rows,moment,name:m.initial,base:[],coupled:[]})
}
for await(const line of createInterface({input:createReadStream(process.argv[2])})){
 const v=JSON.parse(line),c=cases.get(v.id)
 if(!c||v.key!=='base'||v.name!==c.name)continue
 const f=c.rows[v.i]
 assert.equal(f.seconds,v.seconds)
 assert.deepEqual(f.joints.thigh_l.world,v.points.thigh_l)
 c.base.push(c.moment(f.simulation.inverse.rows))
 c.coupled.push(c.moment(v.net))
}
for(const [id,{name,base,coupled}] of cases){
 assert.equal(base.length,61)
 console.log(id,name,'peak Nm, fixed vs coupled',Math.max(...base),Math.max(...coupled))
}
