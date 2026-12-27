import {Vector3} from 'three'
import {bodyProfile} from './mass.js'
export {bodyProfile,gravity} from './mass.js'

export function distal({H,K,A},foot,m=bodyProfile){
 return [[m.foot,foot],[m.shin,K.clone().lerp(A,.45)],[m.patella,K],[m.thigh,H.clone().lerp(K,.4)]]
}
export function upright({hip,pitch,toe,joints,hand,flex,spine,torsoScale=1},m=bodyProfile){
 const axis=new Vector3(0,Math.cos(pitch),Math.sin(pitch)),legs={}
 const body=[[m.pelvis,hip],[m.trunk,hip.clone().addScaledVector(axis,.32*torsoScale)],
   [m.arms,hip.clone().addScaledVector(axis,.504*torsoScale).lerp(hand,.45)]]
 if(flex){
  const X=new Vector3(1,0,0)
  body[1][1].copy(flex.trunk).applyAxisAngle(X,pitch).add(hip)
  body[2][1].addScaledVector(flex.offset.clone().applyAxisAngle(X,pitch),.55)
 }
 if(spine)body[1][1].copy(hip).add(new Vector3(0,spine.y,spine.z))
 for(const [side,s] of [['l',1],['r',-1]]){
  const {H,K,A}=joints[side]
  const parts=distal(joints[side],A.clone().add(new Vector3(.06*s*Math.sin(toe),0,.06*Math.cos(toe))),m)
  body.push(...parts)
  legs[side]={H,K,A,parts}
 }
 return {legs,body}
}
