import {discLoads} from '../../simulation/flexion.js'
import {pressureTarget} from '../../simulation/spine.js'
import {stanceReport} from '../../simulation/reactions.js'
import {attachUpper} from './upper.js'
import {recruitLegs,atGeometry} from '../../families/lower-body/recruit.js'
import {Quaternion} from 'three'
import {bodyProfile} from '../../human/body.js'
import {createSkeleton} from '../../human/skeleton.js'
import {captureFrame} from '../../core/frame.js'
import {createSimulation} from '../../simulation/kernel.js'
import {barSize} from '../../biomechanics/barbell.js'
import {bend} from '../../kinematics/two-link.js'
import {sides,lateral,position as V,massKg} from '../lower-body/support.js'
import {poseLowerBody,poseArm} from '../lower-body/rig.js'
import {pullMeasures as measures} from './balance.js'
import {staticSolver} from '../../simulation/wasm/static.js'
import {geometry,duration} from './geometry.js'

export function createPullModel(id,source){
 const body=bodyProfile(source),rig={...createSkeleton(body),body}
 const {bones,root}=rig
 const center=bones.thigh_l.getWorldPosition(V()).lerp(bones.thigh_r.getWorldPosition(V()),.5)
 const palms={}
 for(const side of sides){
  palms[side]=new Quaternion().setFromAxisAngle(V(1,0,0),-.31)
    .multiply(new Quaternion().setFromAxisAngle(V(0,1,0),Math.PI))
    .multiply(new Quaternion().setFromAxisAngle(V(0,0,1),-lateral(side)*.23))
 }
 const links=Array.from({length:5},(_,i)=>{
  const v=bones['spine_0'+(i+1)].position.clone()
  if(!i)v.add(bones.pelvis.position).sub(center)
  return [v.y,v.z]
 })
 const dimensions={links,...body.dimensions,halfHip:bones.thigh_l.getWorldPosition(V()).x,
   shoulder:bones.upper_arm_l.getWorldPosition(V()).sub(center),
   palm:V(...body.palms.l).applyQuaternion(palms.l)}
 for(const [name,rot] of Object.entries(body.fingers))bones[name].quaternion.fromArray(rot).normalize()
 const local=staticSolver()
 // The two legs, upper body and comparison curves share a prescribed pose.
 // Keep this cache private so callers editing geometry cannot change later solves.
 const recent=new Map()
 function project(p,t){
  const key=JSON.stringify([p,t])
  if(!recent.has(key)){
   if(recent.size>=32)recent.delete(recent.keys().next().value)
   recent.set(key,geometry(p,t,dimensions))
  }
  return recent.get(key)
 }
 function pose(p,t,opts){
  const g=project(p,t)
  const stack=poseLowerBody(rig,center,g,true,opts)
  const shoulders={}
  for(const side of sides){
   const s=lateral(side),palm=palms[side]
   const S=bones['upper_arm_'+side].getWorldPosition(V())
   const W=g.bar.clone().add(V(s*p.grip/200,0,0)).sub(V(...body.palms[side]).applyQuaternion(palm))
   const E=bend(S,W,dimensions.upper,dimensions.lower,S.clone().add(V(s*.25,0,-1)))
   poseArm(rig,side,S,E,W,palm)
   shoulders[side]=S.toArray()
  }
  root.updateMatrixWorld(true)
  const frame=captureFrame(rig,id,t)
  frame.stack=stack
  frame.bending=!!(p.lumbar||p.thoracic)
  frame.equipment.bar={position:g.bar.toArray(),rotation:[0,0,0,1],dimensions:barSize,massKg}
  frame.support=structuredClone(g.loads)
  frame.contact={...g.contact,body:g.contact.body.map(([mass,pos])=>[mass,pos.clone()])}
  frame.shoulders=shoulders
  frame.metrics=measures(g)
  frame.stance=p.stance
  frame.toe=g.toe
  return frame
 }
 const attach=(leg,g,p,s,opts={})=>attachUpper(leg,g,p,dimensions,s,opts,local)
 const simulation=createSimulation({duration,pose,support:stanceReport,loads:frame=>frame.support,recruit:(frame,p,opts)=>{
  const results=recruitLegs(frame,p,{...opts,optimizer:local.solve})
  const g=project(p,frame.t)
  for(const s of sides)results[s]=attach(results[s],g,p,s,opts)
  frame.discs=results.l.pull?.discs
  return results
 }})
 function muscleAt(p,t,side,options){
  const g=project(p,t)
  if(options?.onlyUpper)return attach({},g,p,side,options)
  return attach(atGeometry(g,measures(g),side,{...options,optimizer:local.solve}),g,p,side,options)
 }
 return {...simulation,local,dimensions,muscleAt,discsAt:(p,t,o)=>discLoads(project(p,t),pressureTarget(o?.pressure??12)),measure:(p,t)=>measures(project(p,t)),geometry:(p,t)=>geometry(p,t,dimensions)}
}
