import {physics} from '../../biomechanics/human/physical.js'
import {bendShape} from '../../biomechanics/human/flexion.js'
import {bend} from '../../kinematics/two-link.js'
import {position,lateral,sides,rad,supports,measures as lowerMeasures} from '../../families/lower-body/support.js'
export {position,lateral,sides,rad,massKg} from '../../families/lower-body/support.js'
export const duration=4
export const fraction=t=>.5-.5*Math.cos(Math.PI*Math.min(1,t/.46,(1-t)/.46))
export const rack=bar=>bar==='high'?position(0,.521,-.107):position(0,.453,-.110)
const X=position(1,0,0)
const remaining=(a,x,z=0)=>Math.sqrt(a*a-x*x-z*z)

// Shared by the editor and the bar-free training reference.
export function symmetricLegs({thigh,shin,halfHip,footScale=1},half,toe,sweep,tilt){
 const travel=shin*Math.sin(tilt)
 const kneeZ=travel*Math.cos(toe)
 const kneeX=half-(half-halfHip)*shin/(shin+thigh)*(1-sweep)+travel*Math.sin(toe)
 const ankleY=physics.ankle*footScale
 const kneeY=ankleY+remaining(shin,kneeX-half,kneeZ)
 const leg=remaining(thigh,kneeX-halfHip)
 return {kneeX,kneeY,kneeZ,ankleY,leg}
}

// Build a symmetric target first. The shin and thigh have fixed lengths.
// The femur pitch refers to the sagittal projection, measured from vertical.
export function geometry(p,t,{thigh,shin,halfHip,links,torsoScale=1,footScale=1},options){
 const f=fraction(t),toe=p.toe*rad,half=p.stance/200
 const beta=p.response?.thigh??p.depth*rad*f
 const sweep=Math.sin(f*Math.PI/2)
 // A prescribed change to the ascent only. No force or recruitment overrides.
 const ascent=Math.max(0,Math.min(1,(t-.54)/.30))
 const recoil=(p.rise??0)*Math.sin(Math.PI*ascent)**2
 const tilt=p.response?.shin??(4+(p.shin-4)*sweep-recoil)*rad
 const {kneeX,kneeY,kneeZ,ankleY,leg}=symmetricLegs({thigh,shin,halfHip,footScale},half,toe,sweep,tilt)
 const hip=position(p.shift*.01*f*f,kneeY+leg*Math.cos(beta),kneeZ-leg*Math.sin(beta))
 // Prescribed relative lumbar excursion in the final 30% of descent.
 // Use depth in both directions and zero velocity/acceleration at the joins.
 const u=Math.max(0,Math.min(1,(f-.7)/.3))
 const lumbar=(p.wink??0)*u**3*(10-15*u+6*u*u)
 const curve=-.6*(p.extend??0)/100*f
 const anchor=rack(p.rack).multiplyScalar(torsoScale)
 const flex=lumbar?bendShape(links,anchor,lumbar,0,0,.12+.48*f+curve+(options?.curve??0)):null
 const back=flex?.back.clone()??anchor
 // Keep the bar over the requested bar projection. Solve the torso angle,
 // never stretch the spine or insert a second translation at the shoulders.
 const z=.03+(p.balance*.01-.03)*f
 const ratio=(z-hip.z)/back.length()
 if(!p.response&&(!Number.isFinite(ratio)||Math.abs(ratio)>1))throw RangeError('杠位不可达')
 const pitch=p.response?.pitch??Math.asin(ratio)-Math.atan2(back.z,back.y)
 const bar=back.applyAxisAngle(X,pitch).add(hip)
 const joints={}
 const inward=(p.inward??0)*f*f+(p.cave??0)*Math.sin(Math.PI*ascent)**2
 for(const side of sides){
  const s=lateral(side)
  const H=hip.clone().add(position(s*halfHip,0,0))
  const A=position(s*half,ankleY,0)
  const K=bend(H,A,thigh,shin,position(s*kneeX,kneeY,kneeZ))
  // Rotate the knee about the hip-ankle line without stretching either bone.
  if(inward&&(!p.response||options?.unloadedReference===true)){
   const axis=A.clone().sub(H).normalize()
   K.sub(H).applyAxisAngle(axis,s*inward*rad).add(H)
  }
  joints[side]={H,K,A}
 }
 return {...supports(hip,toe,pitch,bar,joints,flex?{...options,flex}:options),hip,bar,pitch,toe,f,curve,flex}
}

// Chest pitch follows the rack. The hip crosses the pelvis, so the static
// leg model needs the base angle before the extra lumbar rotation.
export function measures(g){
 const m=lowerMeasures(g)
 if(g.flex){
  m.hipPitch=m.pitch
  m.pitch+=g.flex.lumbar
 }
 return m
}
