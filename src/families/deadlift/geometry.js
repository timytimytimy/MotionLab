import {bend} from '../../kinematics/two-link.js'
import {barSize} from '../../biomechanics/barbell.js'
import {position as V,rad,sides,lateral} from '../lower-body/support.js'

import {balance,liftoff} from './balance.js'
export const duration=4
const X=V(1,0,0)
const interpolate=(a,b,t)=>a+(b-a)*t
const remaining=(a,x,z=0)=>Math.sqrt(a*a-x*x-z*z)
export function geometry(p,t,d){
 const {thigh,shin,halfHip,shoulder,palm,arm}=d
 const half=p.stance/200,toe=p.toe*rad
 const phase=Math.min(t,1-t)
 const f=.5-.5*Math.cos(Math.PI*Math.min(1,Math.max(0,(phase-liftoff)/(.46-liftoff))))
 const ankle=.066, floor=barSize.plate/2
 // Starting knee, then the posterior solution for the hip. More abduction
 // shortens the sagittal projection of the femur at wide stances.
 const hipY=p.hip/100
 // Choose a reachable knee pole before IK, leaving 4 degrees for lateral shifts.
 const kx=Math.min(half+.059*Math.sin(toe),halfHip+thigh*Math.sin(46*rad))
 const kz=.087*Math.cos(toe)
 const ky=ankle+remaining(shin,kx-half,kz)
 const hz=kz-remaining(thigh,kx-halfHip,ky-hipY)
 const lock=ankle+remaining(thigh+shin,half-halfHip)-.001
 const z0=p.distance/100
 // At lift-off the bar height is fixed. Solve the projected torso/arm
 // triangle for the shoulder. The bar then follows the hanging arms.
 const back=V(0,shoulder.y,shoulder.z)
 const reach=remaining(arm*.9995,p.grip/200-palm.x-shoulder.x)
 const start=V(0,hipY,hz)
 const wrist=V(0,floor-palm.y,z0-palm.z)
 const pivot=bend(start,wrist,back.length(),reach,V(0,1.6,1)).sub(start)
 const angle=Math.atan2(pivot.z,pivot.y)-Math.atan2(back.z,back.y)
 const drive=f*f
 // Delay hip advance for knee clearance. This is a prescribed path.
 const hip=V(p.shift/100*(1-f),interpolate(hipY,lock,f),hz*(1-drive*drive)-.05*Math.sin(Math.PI*f)**2)
 const pitch=interpolate(angle,2*rad,.44*f+.56*drive)
 const shoulders=back.applyAxisAngle(X,pitch).add(hip)
 const target=interpolate(z0,.112,f)
 const joints={}
 for(const side of sides){
  const s=lateral(side),H=hip.clone().add(V(s*halfHip,0,0))
  const A=V(s*half,ankle,0)
  const pole=V(s*kx,ky,kz)
  const K=bend(H,A,thigh,shin,pole)
  joints[side]={H,K,A}
 }
 // A reduced shank envelope routes the shaft past both knees. Recompute
 // height from the arm constraint as the horizontal target is corrected.
 const bar=V(hip.x,0,target)
 for(let i=0;i<5;i++){
  bar.y=shoulders.y-remaining(reach,shoulders.z-bar.z+palm.z)+palm.y
  if(i===4)break
  bar.z=target
  for(const {K,A} of Object.values(joints)){
   const u=Math.min(1,(bar.y-A.y)/(K.y-A.y))
   const fade=Math.min(1,Math.max(0,(bar.y-K.y)/.18))
   const clearance=(K.z*u+.038+.014*Math.min(1,Math.max(0,(u-.45)/.3)))*(1-fade*fade*(3-2*fade))
   bar.z=Math.max(bar.z,clearance)
  }
 }
 return {...balance(hip,bar,pitch,toe,joints,phase),hip,bar,pitch,toe,f}
}
