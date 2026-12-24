import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
import {liftPlan} from '../../src/families/lower-body/compensation.js'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
const rows=[]
for(const motion of [conv,sumo]){
 const model=motion.createModel()
 model.local.connect(()=>{},gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
 for(const mode of ['core','quad']){
  const plan=await liftPlan(motion,model,motion.makePreset('standard'),motion.readExtra({}),mode)
  for(const candidate of plan.candidates.slice(0,3)){
   const {pose:p,settings}=candidate,t=motion.start
   const f=model.solve(p,t,settings),g=model.geometry(p,t),leg=f.simulation.recruitment.r
   rows.push({id:motion.id,mode,t,p,pitch:g.pitch,load:f.contact.carried,pressure:settings.pressure??12,
    hip:g.hip.toArray(),bar:g.bar.toArray(),toe:g.toe,
    legs:['l','r'].map(s=>['H','K','A'].map(k=>g.legs[s][k])),
    arm:['upper_arm_r','forearm_r','hand_r'].map(n=>f.joints[n].world),
    y:leg.y,raw:leg.pull.r.y,core:leg.pull.forces,wrist:leg.pull.wr.y})
  }
 }
}
console.log(JSON.stringify(rows))
