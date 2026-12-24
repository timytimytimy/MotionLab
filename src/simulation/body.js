// RLU2023 masses in kg. COMs reduced onto the editor skeleton in world metres.
import {Vector3} from 'three'
export const gravity=9.81
export const bodyProfile=Object.freeze({
 pelvis:11.777,trunk:26.8266,arms:7.41,foot:1.5666,shin:3.7075,patella:.0862,thigh:9.3014,
 get kg(){return this.pelvis+this.trunk+this.arms+2*(this.foot+this.shin+this.patella+this.thigh)}
})
export function distal({H,K,A},foot,m=bodyProfile){
 return [[m.foot,foot],[m.shin,K.clone().lerp(A,.45)],[m.patella,K],[m.thigh,H.clone().lerp(K,.4)]]
}
export function upright({hip,pitch,toe,joints,hand,flex,spine},m=bodyProfile){
 const axis=new Vector3(0,Math.cos(pitch),Math.sin(pitch)),legs={}
 const body=[[m.pelvis,hip],[m.trunk,hip.clone().addScaledVector(axis,.32)],
   [m.arms,hip.clone().addScaledVector(axis,.504).lerp(hand,.45)]]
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
