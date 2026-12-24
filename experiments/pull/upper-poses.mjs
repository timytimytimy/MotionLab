import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
const samples=[]
for(const motion of [conv,sumo]){
 const model=motion.createModel()
 for(const key of motion.menu[0].ids.filter(k=>k!=='custom')){
  const p=motion.makePreset(key)
  for(const t of [0,.025,.04,.12,.23,.33,.41,.5]){
   const f=model.solve(p,t,{muscles:false}),g=model.geometry(p,t)
   samples.push({id:motion.id,key,t,p,pitch:g.pitch,load:f.contact.carried,
    hip:g.hip.toArray(),bar:g.bar.toArray(),arm:['upper_arm_r','forearm_r','hand_r'].map(n=>f.joints[n].world)})
  }
 }
}
console.log(JSON.stringify(samples))
