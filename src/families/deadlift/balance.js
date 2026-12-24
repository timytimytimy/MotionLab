// Sagittal lift, 3D segment coordinates. World +X left, +Y up, +Z forward.
// RLU2023 masses (kg), paired patella assigned to the knee. COM offsets are
// reduced onto the display skeleton; arms pooled at the shoulder/hand line.
import {position as V,rad,sides,lateral,massKg,measures} from '../lower-body/support.js'
import {resolveLoads} from '../../simulation/kernel.js'
export const bodyKg=75.337,liftoff=.04
const g=9.81
export function balance(hip,bar,pitch,toe,joints,phase){
 const up=V(0,Math.cos(pitch),Math.sin(pitch)),legs={},loads={}
 const shoulder=hip.clone().addScaledVector(up,.504)
 const body=[[11.777,hip],[26.8266,hip.clone().addScaledVector(up,.32)],
   [7.41,shoulder.lerp(bar,.45)]]
 for(const side of sides){
  const s=lateral(side),{K,H,A}=joints[side]
  const foot=A.clone().add(V(.06*s*Math.sin(toe),0,.06*Math.cos(toe)))
  const parts=[[1.5666,foot],[3.7075,K.clone().lerp(A,.45)],[.0862,K],[9.3014,H.clone().lerp(K,.4)]]
  body.push(...parts)
  const u=K.clone().sub(H),v=A.clone().sub(K)
  const tilt=Math.atan2(u.z,-u.y)
  const kneeAxis=u.clone().cross(v).normalize()
  const ankleAxis=V(Math.cos(toe),0,-s*Math.sin(toe))
  legs[side]={H,K,A,parts,kneeAxis,ankleAxis,tilt,
   // Reduced pelvis/trunk partition, not a measured pelvic angle.
   hipAngle:(.55*pitch+tilt)/rad,spread:Math.atan2(s*u.x,Math.hypot(u.y,u.z))/rad,
   kneeAngle:u.angleTo(v)/rad,shinAngle:Math.atan2(-v.z,-v.y)/rad,
   ankleAngle:Math.atan2(-s*Math.sin(toe)*v.x-Math.cos(toe)*v.z,-v.y)/rad}
 }
 const first=body.reduce((sum,[kg,p])=>sum.addScaledVector(p,kg),V())
 // Where unloaded posture would tip behind the heel, begin with the minimum
 // hand preload. The plates carry the rest until the lift-off event.
 const heel=-.065*Math.cos(toe)
 const preload=Math.max(0,(bodyKg*heel-first.z)/(bar.z-heel))
 const ramp=.5-.5*Math.cos(Math.PI*Math.min(1,phase/liftoff))
 const carried=preload+(massKg-preload)*ramp
 const total=bodyKg+carried
 const {x,z}=first.addScaledVector(bar,carried).divideScalar(total)
 const along=Math.min(.185,z/Math.cos(toe))
 const medial=z>.185*Math.cos(toe)?(z-.185*Math.cos(toe))/Math.sin(toe):0
 const span=joints.l.A.x+along*Math.sin(toe)-medial*Math.cos(toe)
 if(preload>massKg||medial>.045+1e-8||along<-.065-1e-8||Math.abs(x)>=span)throw RangeError('支撑点超出足底')
 const weight=total*g
 let numerator=0,denominator=0
 for(const side of sides){
  const s=lateral(side),leg=legs[side]
  leg.share=50*(1+s*x/span)
  const F=leg.share*weight/100
  // Equal and opposite shear. Minimize squared frontal GRF moments at
  // hip/knee plus a shear penalty scaled by hip height. No AP acceleration.
  for(const J of [leg.H,leg.K]){
   numerator+=J.y*(span-s*J.x)*F
   denominator+=J.y**2+(.85*leg.H.y)**2
  }
 }
 const shear=Math.max(0,Math.min(numerator/denominator,.5*weight*Math.min(legs.l.share,legs.r.share)/100))
 for(const side of sides){
  const s=lateral(side),leg=legs[side],{H,K,A,parts}=leg
  leg.cop=V(s*span,0,z)
  const points={hip:H.toArray(),knee:K.toArray(),ankle:A.toArray()}
  const path=Object.keys(points)
  const contacts=[{path,point:leg.cop.toArray(),forceN:[-s*shear,weight*leg.share/100,0],source:'foot'}]
  // Bottom-up free bodies. Proximal weights already enter through GRF.
  parts.forEach(([kg,p],i)=>contacts.push({point:p.toArray(),forceN:[0,-kg*g,0],
   path:path.slice(0,[3,2,2,1][i]),source:'segment'}))
  loads[side]={points,contacts}
 }
 return {legs,loads,contact:{carried,plateN:g*(massKg-carried),shear,along,medial,weight,body}}
}
export function pullMeasures(pose){
 const m=measures(pose)
 m.barZ=100*pose.bar.z
 // Include the full bar mass even while the floor supports the plates.
 m.systemZ=100*pose.contact.body.reduce((sum,[kg,P])=>sum+kg*P.z,massKg*pose.bar.z)/(bodyKg+massKg)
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
