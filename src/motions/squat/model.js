import {freeSquat} from './free.js'
import {releaseTrial} from './release.js'
import {stanceReport} from '../../biomechanics/human/reactions.js'
import {staticSolver} from '../../../packages/optimizer-clarabel/static.js'
import {supports} from '../../families/lower-body/support.js'
import {localUpper} from './wasm/client.js'
import {attach} from './upper.js'
import {recruitLegs,atGeometry} from '../../families/lower-body/recruit.js'
import {poseLowerBody,poseArm} from '../../families/lower-body/rig.js'
import {Quaternion} from 'three'
import {bodyProfile} from '../../human/body.js'
import {spineLinks} from '../../human/stack.js'
import {createSkeleton} from '../../human/skeleton.js'
import {captureFrame} from '../../core/frame.js'
import {createSimulation} from '../../simulation/kernel.js'
import {barSize} from '../../biomechanics/barbell.js'
import {bend} from '../../kinematics/two-link.js'
import {sides,lateral,position as V,geometry,measures,rad,rack,duration,massKg} from './geometry.js'

const q=()=>new Quaternion()
const Z=V(0,0,1)
// Arm IK in torso space. Cache the result while only the leg strategy changes.
function grip(rig,p,center,moving){
 const {bones,body}=rig
 for(const [name,rot] of Object.entries(body.fingers))bones[name].quaternion.fromArray(rot).normalize()
 for(const side of sides){
  const s=lateral(side),get=name=>bones[name+'_'+side]
  const arm=get('upper_arm'),fore=get('forearm'),hand=get('hand'),radius=get('radius')
  const lower=radius.position.clone().add(hand.position)
  const S=arm.getWorldPosition(V())
  const G=moving?moving.bar.clone():rack(p.rack).multiplyScalar(body.surface.torsoScale??1).add(center);G.x=s*p.grip/200
  const palm=q().setFromAxisAngle(Z,(180-s*12)*rad)
  const axis=V(1,0,0)
  if(moving)palm.premultiply(q().setFromAxisAngle(axis,moving.pitch))
  const W=G.clone().sub(V(...body.palms[side]).applyQuaternion(palm))
  const pole=V(s*.62,-1,-.82)
  if(moving)pole.applyAxisAngle(axis,moving.pitch)
  const E=bend(S,W,fore.position.length(),lower.length(),S.clone().add(pole))
  poseArm(rig,side,S,E,W,palm)
 }
}
export function createModel(source){
 const upper=localUpper(),legs=staticSolver()
 const local={...upper,get canCouple(){return upper.canCouple},get revision(){return upper.revision},
  connect(draw,bytes){legs.connect(draw,bytes);upper.connect(draw,bytes)},
  dispose(){legs.dispose();upper.dispose()}}
 const body=bodyProfile(source),rig={...createSkeleton(body),body}
 const {bones,root}=rig
 const center=bones.thigh_l.getWorldPosition(V()).lerp(bones.thigh_r.getWorldPosition(V()),.5)
 const dimensions={...body.dimensions,links:spineLinks(bones,center),halfHip:bones.thigh_l.getWorldPosition(V()).x}
 const project=(p,t,o={})=>geometry(p,t,dimensions,{curve:o.curve,massKg:o.kg??o.massKg??massKg,profile:body.personal?.mass,footScale:dimensions.footScale})
 let lastGrip
 function pose(p,t,opts){
  const g=opts.dynamic?.pose??project(p,t,opts)
  const key=p.grip+'/'+p.rack
  if(!g.rackContact&&lastGrip!==key){
   root.position.set(0,0,0);root.quaternion.identity()
   for(let i=1;i<=5;i++)bones['spine_0'+i].quaternion.identity()
   grip(rig,p,center)
   lastGrip=key
  }
  const stack=poseLowerBody(rig,center,g,false,opts)
  if(g.rackContact){
   grip(rig,p,center,g)
   root.updateMatrixWorld(true)
   lastGrip=null
  }
  const frame=captureFrame(rig,'squat',t)
  frame.stack=stack
  if(g.flex)frame.columnPose={pitch:g.pitch,pelvis:stack.pelvis,flex:g.flex}
  frame.equipment.bar={position:g.bar.toArray(),rotation:[0,0,0,1],dimensions:barSize,massKg:opts.kg??opts.massKg??massKg}
  if(g.rackContact){
   const {plate,shaft}=g.rackContact
   frame.equipment.bar.rotation=q().setFromAxisAngle(V(1,0,0),shaft).toArray()
   frame.equipment.bar.plateAngle=plate
  }
  frame.support=g.loads
  frame.contact=g.contact
  frame.metrics=measures(g)
  frame.stance=p.stance
  frame.toe=g.toe
  return frame
 }
 const simulation=createSimulation({body,id:'squat',duration,pose,support:(f,c,p,o)=>o.dynamic?.support??stanceReport(f,c,p,o),loads:frame=>frame.support,recruit:(frame,p,opts)=>{
  if(opts.dynamic)return {l:opts.dynamic.result,r:opts.dynamic.result,method:opts.dynamic.method??"planar-forward-inverse"}
  const result=recruitLegs(frame,p,{...opts,optimizer:legs.solve})
  for(const s of sides)result[s]=attach(result[s],p,frame.metrics.pitch,opts,local)
  return result
 }})
 function muscleAt(p,t,side,options){
  const g=project(p,t)
  const m=measures(g),r=atGeometry(g,m,side,{...options,optimizer:legs.solve})
  return options?.skipUpper?r:attach(r,p,m.pitch,options,local)
 }
 // Quasi-static equivalent: transfer the moved bar projection to the two
 // feet and rerun the existing leg recruitment at fixed lower joint angles.
 function supportAt(p,mm){
  const g=project(p,.5)
  const moved=g.bar.clone()
  moved.z+=mm/1000
  Object.assign(g,supports(g.hip,g.toe,g.pitch,moved,g.legs,{hand:g.bar,flex:g.flex}))
  return atGeometry(g,measures(g),'l',{optimizer:legs.solve}).sums
 }
 return {...simulation,free:(p,loss,dt)=>freeSquat(p,project(p,.5),local,legs.solve,dt,loss),release:(p,loss,dt)=>releaseTrial(p,project(p,.5),local,legs.solve,loss,dt),supportAt,local,dimensions,muscleAt,measure:(p,t)=>measures(project(p,t)),geometry:project}
}
