import {Quaternion} from 'three'
import {bodyProfile} from '../../human/body.js'
import {createSkeleton} from '../../human/skeleton.js'
import {captureFrame} from '../../core/frame.js'
import {createSimulation} from '../../simulation/kernel.js'
import {barSize} from '../../biomechanics/barbell.js'
import {bend,orient} from '../../kinematics/two-link.js'
import {sides,lateral,position as V,geometry,measures,rad,rack,duration,massKg} from './geometry.js'

const q=()=>new Quaternion()
const X=V(1,0,0),Y=V(0,1,0),Z=V(0,0,1)
function setWorld(bone,world){
 bone.quaternion.copy(bone.parent.getWorldQuaternion(q()).invert().multiply(world))
}
function ease(bones,axes,base,side){
 for(const i of [1,2]){
  const b=bones[base+'_ease'+i+'_'+side]
  if(b)b.quaternion.identity().slerp(bones[base+'_'+side].quaternion,axes[b.name].ease.share)
 }
}
// Arm IK in torso space. Cache the result while only the leg strategy changes.
function grip(rig,p,center){
 const {bones,body}=rig
 for(const [name,rot] of Object.entries(body.fingers))bones[name].quaternion.fromArray(rot).normalize()
 for(const side of sides){
  const s=lateral(side),get=name=>bones[name+'_'+side]
  const arm=get('upper_arm'),fore=get('forearm'),hand=get('hand'),radius=get('radius')
  const lower=radius.position.clone().add(hand.position)
  const S=arm.getWorldPosition(V())
  const G=rack(p.rack).add(center);G.x=s*p.grip/200
  const palm=q().setFromAxisAngle(Z,(180-s*12)*rad)
  const W=G.clone().sub(V(...body.palms[side]).applyQuaternion(palm))
  const E=bend(S,W,fore.position.length(),lower.length(),S.clone().add(V(s*.62,-1,-.82)))
  const u=E.clone().sub(S),v=W.clone().sub(E),h=u.clone().cross(v).normalize()
  const hinge=V(...body.axes[fore.name].dof.flexion)
  setWorld(arm,orient(fore.position,hinge,u,h))
  setWorld(fore,orient(lower,hinge,v,h))
  const twist=fore.getWorldQuaternion(q()).invert().multiply(palm)
  const a=V(twist.x,twist.y,twist.z).projectOnVector(hand.position)
  radius.quaternion.set(a.x,a.y,a.z,twist.w).normalize()
  setWorld(hand,palm)
  for(const name of ['radius','upper_arm','forearm'])ease(bones,body.axes,name,side)
 }
}
export function createModel(source){
 const body=bodyProfile(source),rig={...createSkeleton(body),body}
 const {bones,root}=rig
 const center=bones.thigh_l.getWorldPosition(V()).lerp(bones.thigh_r.getWorldPosition(V()),.5)
 const dimensions={...body.dimensions,halfHip:bones.thigh_l.getWorldPosition(V()).x}
 const project=(p,t)=>geometry(p,t,dimensions)
 let lastGrip
 function pose(p,t){
  const g=project(p,t)
  const key=p.grip+'/'+p.rack
  if(lastGrip!==key){
   root.position.set(0,0,0);root.quaternion.identity()
   grip(rig,p,center)
   lastGrip=key
  }
  root.quaternion.setFromAxisAngle(X,g.pitch)
  root.position.copy(g.hip).sub(center.clone().applyQuaternion(root.quaternion))
  bones.neck_01.quaternion.setFromAxisAngle(X,-g.pitch*.37)
  bones.neck_02.quaternion.setFromAxisAngle(X,-g.pitch*.27)
  for(const side of sides){
   const {H,K,A}=g.legs[side],s=lateral(side),get=id=>bones[id+'_'+side]
   const thigh=get('thigh'),shin=get('shin'),foot=get('foot')
   const axis=V(Math.cos(g.toe),0,-s*Math.sin(g.toe))
   setWorld(thigh,orient(shin.position,X,K.clone().sub(H),axis))
   setWorld(shin,orient(foot.position,X,A.clone().sub(K),axis))
   const toes=get('toes').position
   setWorld(foot,q().setFromAxisAngle(Y,s*g.toe-Math.atan2(toes.x,toes.z)))
   for(const name of ['thigh','shin'])ease(bones,body.axes,name,side)
  }
  root.updateMatrixWorld(true)
  const frame=captureFrame(rig,'squat',t)
  frame.equipment.bar={position:g.bar.toArray(),rotation:[0,0,0,1],dimensions:barSize,massKg}
  frame.support=g.loads
  frame.metrics=measures(g)
  frame.stance=p.stance
  frame.toe=g.toe
  return frame
 }
 const simulation=createSimulation({duration,pose,loads:frame=>frame.support})
 return {...simulation,dimensions,measure:(p,t)=>measures(project(p,t)),geometry:project}
}
