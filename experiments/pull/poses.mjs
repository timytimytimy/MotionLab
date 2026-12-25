import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
const samples=[]
for(const motion of [conv,sumo]){
 const model=motion.createModel()
 for(const key of motion.menu[0].ids.filter(k=>k!=='custom')){
  const p=motion.makePreset(key)
  for(const i of [0,6,9.6,20,30,40,52,64,84,108,120]){
   const g=model.geometry(p,i/240)
   samples.push({id:motion.id,key,i,t:i/240,p,hip:g.hip,bar:g.bar,pitch:g.pitch,toe:g.toe,
    legs:['l','r'].map(s=>['H','K','A'].map(k=>g.legs[s][k]))})
  }
 }
}
console.log(JSON.stringify(samples))
