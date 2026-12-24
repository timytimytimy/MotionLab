import {Quaternion} from 'three'
import {orient} from '../../kinematics/two-link.js'
import {sides,lateral,position as V} from './support.js'
const q=()=>new Quaternion()
const X=V(1,0,0),Y=V(0,1,0)
function setWorld(bone,world){
 bone.quaternion.copy(bone.parent.getWorldQuaternion(q()).invert().multiply(world))
}
function ease(bones,axes,base,side){
 for(const i of [1,2]){
  const b=bones[base+'_ease'+i+'_'+side]
  if(b)b.quaternion.identity().slerp(bones[base+'_'+side].quaternion,axes[b.name].ease.share)
 }
}
export function poseArm({bones,body},side,S,E,W,palm){
  const get=name=>bones[name+'_'+side]
  const arm=get('upper_arm'),fore=get('forearm'),hand=get('hand'),radius=get('radius')
  const lower=radius.position.clone().add(hand.position)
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
export function poseLowerBody({bones,body,root},center,g){
  root.quaternion.setFromAxisAngle(X,g.pitch)
  root.position.copy(g.hip).sub(center.clone().applyQuaternion(root.quaternion))
  bones.neck_01.quaternion.setFromAxisAngle(X,-g.pitch*.37)
  bones.neck_02.quaternion.setFromAxisAngle(X,-g.pitch*.27)
  for(const side of sides){
   const {H,K,A}=g.legs[side],s=lateral(side),get=id=>bones[id+'_'+side]
   const thigh=get('thigh'),shin=get('shin'),foot=get('foot')
   const axis=g.legs[side].kneeAxis??V(Math.cos(g.toe),0,-s*Math.sin(g.toe))
   setWorld(thigh,orient(shin.position,X,K.clone().sub(H),axis))
   setWorld(shin,orient(foot.position,X,A.clone().sub(K),axis))
   const toes=get('toes').position
   setWorld(foot,q().setFromAxisAngle(Y,s*g.toe-Math.atan2(toes.x,toes.z)))
   for(const name of ['thigh','shin'])ease(bones,body.axes,name,side)
  }
  root.updateMatrixWorld(true)
}
