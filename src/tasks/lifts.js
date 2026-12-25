// Prescribed V61 trials. These describe the inputs, not predicted trajectories.
export const bench=Object.freeze({
 kind:'pad',supine:true,headPad:true,
 clock:t=>t>.5?t+.055*Math.sin(4*Math.PI*t)-.008*(1-Math.cos(4*Math.PI*t)):t,
 candidate:{key:'touch',label:'触胸点',step:2,min:9,max:23,unit:' cm'}
})
export const squat=Object.freeze({
 kind:'rack',backContact:true,pressureCoupling:true,
 clock:t=>(t<.5 ? .92*t : 1-.92*(1-t))-.06*Math.sin(2*Math.PI*t),
 candidate:{key:'shin',label:'小腿前倾',step:3,min:24,max:44,unit:'°'}
})
export const pull=Object.freeze({
 kind:'floor',plateSupport:true,
 trial:(o,event)=>({column:true,collapse:true,loss:event?o.loss??65:0}),
 candidate:{key:'hip',label:'起拉髋高',step:2,min:49,max:64,unit:' cm'}
})

// Compatibility lookup for recorded trials. New callers can supply a descriptor.
export const hinge=Object.freeze({kind:'hinge'})
const presets=new Map([['elbow-demo',hinge],['bench',bench],['squat',squat],['deadlift',pull],['sumo-deadlift',pull]])
export const taskFor=id=>typeof id==='object'&&id?id:presets.get(id)??{}

// Local coordinates are displacements about the initial loaded pose.
// Each adapter specifies constraints, task axes and small-signal gains.
export function responseSpec(task,p,f){
 const start=f.equipment.bar.position,deg=Math.PI/180
 if(task.supine)return {
  K:[700,130],z:1,
  pose:([y,a])=>({...p,response:{height:start[1]+y,roll:a}}),
  disturbance:(loss,kg,side)=>[-kg*9.81*loss/2,(side==='r'?1:-1)*kg*9.81*loss*p.grip/400]
 }
 const pitch=f.metrics.pitch*deg
 if(task.plateSupport){
  const [,y,z]=f.joints.thigh_l.world
  // At the start of a tilted pull the pelvis and shoulder chord differ.
  const basePitch=p.posteriorTilt&&f.columnPose?f.columnPose.pitch:pitch
  return {
   K:[900,3600,650,850],z:3,
   pose:([dy,dz,angle,flex])=>({...p,lumbar:(p.lumbar??0)+flex/deg,
    response:{height:y+dy,z:z+dz,pitch:basePitch+angle}}),
   disturbance:(loss,kg,side,moment)=>[0,0,0,loss*moment]
  }
 }
 return {
  K:[190,320,500],z:2,
  pose:([a,b,c])=>({...p,response:{thigh:p.depth*deg+a,shin:p.shin*deg+b,pitch:pitch+c}}),
  disturbance:(loss,kg,side,moment)=>[0,0,loss*moment]
 }
}
