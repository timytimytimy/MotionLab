import {segments} from '../../src/simulation/segments.js'
for(const id of ['bench','squat','deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default,a=m.createModel(),p=m.makePreset(m.initial)
 for(let i=0;i<=100;i++){
  const f=a.solve(p,i/100,{muscles:false})
  console.log(JSON.stringify({id,i,parts:segments(f,p),duration:4,point:f.equipment.bar.position,plate:f.contact?.plateN??0}))
 }
}
