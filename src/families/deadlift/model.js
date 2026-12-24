import {sectionMasses} from '../../biomechanics/human/column.js'
import {eventHistory} from '../../biomechanics/human/flexion-event.js'
import {stanceReport} from '../../biomechanics/human/reactions.js'
import {attachUpper,torso} from './upper.js'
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
import {staticSolver} from '../../../packages/optimizer-clarabel/static.js'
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
 const dimensions={links,profile:body.personal?.mass,...body.dimensions,halfHip:bones.thigh_l.getWorldPosition(V()).x,
   shoulder:bones.upper_arm_l.getWorldPosition(V()).sub(center),
   palm:V(...body.palms.l).applyQuaternion(palms.l)}
 for(const [name,rot] of Object.entries(body.fingers))bones[name].quaternion.fromArray(rot).normalize()
 const local=staticSolver()
 // The two legs, upper body and comparison curves share a prescribed pose.
 // Keep this cache private so callers editing geometry cannot change later solves.
 const recent=new Map()
 function project(p,t,curve=0){
  const key=JSON.stringify([p,t,curve])
  if(!recent.has(key)){
   if(recent.size>=32)recent.delete(recent.keys().next().value)
   recent.set(key,geometry(p,t,dimensions,curve))
  }
  return recent.get(key)
 }
 const histories=new Map()
 function samplePose(p,t,o={}){
  const kg=o.kg??o.massKg??p.kg??massKg,base={...p,kg}
  if(!o.column||!o.collapse)return project(base,t,o.curve)
  const input={kg,pressure:o.pressure??12,power:(o.power??1)*(o.backLimit??100)/100,
   onset:o.onset??.48,loss:o.loss??65,initial:o.singleHistory?0:o.initial??15,...(o.singleHistory?{singleHistory:true}:{})}
  const key=JSON.stringify([base,input,o.curve])
  if(!histories.has(key)){
   if(histories.size>=4)histories.delete(histories.keys().next().value)
   histories.set(key,eventHistory(input,time=>project(base,time,o.curve)))
  }
  const state=histories.get(key)[Math.round(800*t)]
  const extra=Math.min(24-p.lumbar,state.extra)
  const adjust=o.compensate===false?0:extra/24
  const pose={...base,lumbar:p.lumbar+extra,thoracic:Math.min(18,p.thoracic+.46*extra),
   hip:Math.min(id==='deadlift'?64:57,p.hip+3*adjust),kneeStart:Math.max(40,p.kneeStart-12*adjust)}
  const g=project(pose,t,o.curve)
  return {...g,event:{...state,extra:extra*(1-g.f),
   hipDelta:(pose.hip-p.hip)*(1-g.f)}}
 }
 function resolve(p,t,o={}){
  const g=samplePose(p,t,o)
  if(!g.event||o.motor)return g
  // Symmetric window on final constrained poses. The arms and bar are
  // prescribed external loads in this reduced trunk experiment.
  const dt=.08
  const at=u=>sectionMasses(samplePose(p,Math.max(0,Math.min(1,u)),o))
  const before=at(t-dt/duration),after=at(t+dt/duration)
  const particles=sectionMasses(g).map((r,i)=>({...r,prev:before[i].now,next:after[i].now}))
  return {...g,particles,dt}
 }
 function pose(p,t,opts){
  const g=resolve(p,t,opts)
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
  frame.bending=!!g.flex
  if(opts.motor)frame.columnPose={flex:g.flex,event:g.event,pitch:g.pitch,pelvis:g.spine.pelvis}
  frame.equipment.bar={position:g.bar.toArray(),rotation:[0,0,0,1],dimensions:barSize,massKg:g.kg}
  frame.support=structuredClone(g.loads)
  frame.contact={...g.contact,body:g.contact.body.map(([mass,pos])=>[mass,pos.clone()])}
  frame.shoulders=shoulders
  frame.metrics=measures(g)
  frame.stance=p.stance
  frame.toe=g.toe
  return frame
 }
 const attach=(leg,g,p,s,opts={})=>attachUpper(leg,g,p,dimensions,s,opts,local)
 const simulation=createSimulation({id,body,duration,pose,support:stanceReport,loads:frame=>frame.support,recruit:(frame,p,opts)=>{
  const results=recruitLegs(frame,p,{...opts,optimizer:local.solve})
  const g=resolve(p,frame.t,opts)
  for(const s of sides)results[s]=attach(results[s],g,p,s,opts)
  frame.discs=results.l.pull?.discs
  return results
 }})
 function muscleAt(p,t,side,options){
  const g=resolve(p,t,options)
  if(options?.onlyUpper)return attach({},g,p,side,options)
  return attach(atGeometry(g,measures(g),side,{...options,optimizer:local.solve}),g,p,side,options)
 }
 return {...simulation,local,dimensions,resolve,muscleAt,discsAt:(p,t,o={})=>torso(resolve(p,t,o),o,local).discs,measure:(p,t,o)=>measures(resolve(p,t,o)),geometry:(p,t)=>geometry(p,t,dimensions)}
}
