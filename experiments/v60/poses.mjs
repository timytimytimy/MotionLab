import {segments} from '../../src/simulation/segments.js'
import {problem} from '../../src/families/lower-body/recruit.js'
for(const id of ['bench','squat','deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default,a=m.createModel(),p=m.makePreset(m.initial)
 for(const event of [false,true])for(let i=0;i<=100;i++){
  let t=i/100
  if(event&&id==='squat')t=t<.5?.92*t:1-.92*(1-t)
  if(event&&id==="squat")t-=.06*Math.sin(2*Math.PI*i/100)
  if(event&&id==='bench'&&t>.5)t+=.055*Math.sin(4*Math.PI*t)-.008*(1-Math.cos(4*Math.PI*t))
  const o=id.includes('deadlift')?{kg:180,column:true,collapse:true,loss:event?65:0,power:1.8,gripLimit:1000}:{}
  const f=a.solve(p,t,{...o,muscles:false})
  const leg=id==='bench'?null:problem(f.simulation.chains.l,f.metrics,f.toe,'l')
  if(i===50&&!event)console.error(id,Object.keys(f),leg?.q,leg?.demand)
  console.log(JSON.stringify({id,event,i,parts:segments(f,p),duration:4,point:f.equipment.bar.position,plate:f.contact?.plateN??0,j:Object.fromEntries(Object.entries(f.joints).map(([k,v])=>[k,v.world])),leg,grip:p.grip,extra:f.bending?.extra}))
 }
}
