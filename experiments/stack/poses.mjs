import squat from '../../src/motions/squat/index.js'
import dead from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
const poses=[]
for(const motion of [squat,dead,sumo]){
 const model=motion.createModel()
 for(const preset of motion===squat?['high','low']:[motion.initial]){
  const p=motion.makePreset(preset)
  for(let i=0;i<=100;i++){
   const t=i/100,g=model.geometry(p,t)
   poses.push({id:motion.id,preset,t,hip:g.hip.toArray(),pitch:g.pitch,f:g.f,bar:g.bar.toArray()})
  }
 }
}
console.log(JSON.stringify(poses))
