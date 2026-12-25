import {rad,sides,lateral,massKg,measures} from '../lower-body/support.js'
import {resolveLoads} from '../../simulation/kernel.js'
import {bodyProfile} from '../../biomechanics/human/body.js'
import {standing} from '../../biomechanics/human/balance.js'
export const bodyKg=bodyProfile.kg,liftoff=.04
export function balance(hip,bar,pitch,toe,joints,phase,flex,spine,kg=massKg,profile,footScale){
 const transfer=.5-.5*Math.cos(Math.PI*Math.min(1,phase/liftoff))
 const result=standing({hip,bar,pitch,toe,joints,massKg:kg,transfer,profile,footScale,shearPrior:true,flex,spine})
 for(const side of sides){
  const s=lateral(side),{K,H,A}=joints[side]
  const u=K.clone().sub(H),v=A.clone().sub(K)
  const tilt=Math.atan2(u.z,-u.y)
  // Express the hip-to-knee vector in the actual pelvic coordinate system.
  const c=Math.cos(spine.pelvis),sn=Math.sin(spine.pelvis)
  const hipAngle=Math.atan2(c*u.z-sn*u.y,-(c*u.y+sn*u.z))/rad
  const kneeAxis=u.clone().cross(v).normalize()
  const ankleAxis=A.clone().set(Math.cos(toe),0,-s*Math.sin(toe))
  Object.assign(result.legs[side],{kneeAxis,ankleAxis,tilt,
   hipAngle,spread:Math.atan2(s*u.x,Math.hypot(u.y,u.z))/rad,
   kneeAngle:u.angleTo(v)/rad,shinAngle:Math.atan2(-v.z,-v.y)/rad,
   ankleAngle:Math.atan2(-s*Math.sin(toe)*v.x-Math.cos(toe)*v.z,-v.y)/rad})
 }
 return result
}
export function pullMeasures(pose){
 const m=measures(pose)
 m.posteriorTilt=pose.posteriorTilt??0
 if(pose.flex){
  const {back,offset}=pose.flex
  m.pitch+=(Math.atan2(back.z,back.y)-Math.atan2(back.z-offset.z,back.y-offset.y))/rad
 }
 m.barZ=100*pose.bar.z
 // Include the full bar mass even while the floor supports the plates.
 const kg=pose.kg??massKg
 m.systemZ=100*pose.contact.body.reduce((sum,[kg,P])=>sum+kg*P.z,kg*pose.bar.z)/(pose.contact.bodyKg+kg)
 for(const side of sides){
  const leg=pose.legs[side],s=lateral(side)
  const {hip,knee,ankle}=resolveLoads(pose.loads[side]).momentsNm
  const proj=(w,axis)=>w[0]*axis.x+w[1]*axis.y+w[2]*axis.z
  const q=[leg.hipAngle,-leg.spread,leg.kneeAngle,leg.ankleAngle]
  const demand=[hip[0],s*(Math.cos(leg.tilt)*hip[2]+Math.sin(leg.tilt)*hip[1]),
   -proj(knee,leg.kneeAxis),proj(ankle,leg.ankleAxis)]
  // Report remaining 3D load components separately. They do not enter
  // the four-coordinate active recruitment model.
  const shank=leg.K.clone().sub(leg.A).normalize()
  const femur=leg.H.clone().sub(leg.K).normalize()
  const kneeFront=leg.kneeAxis.clone().cross(shank)
  Object.assign(m[side],{q,demand,kneeExtension:-demand[2],hipAdduction:demand[1],
   kneeFrontal:s*proj(knee,kneeFront),kneeAxial:s*proj(knee,shank),
   hipAxial:s*proj(hip,femur),ankleRoll:s*ankle[2]*Math.cos(pose.toe)+ankle[0]*Math.sin(pose.toe),
   ankleAngle:q[3],spread:leg.spread})
 }
 return m
}
