import {Vector3} from 'three'
import {stackAngles} from './stack.js'
import {bodyProfile as mass,gravity} from './body.js'
const X=new Vector3(1,0,0),rad=Math.PI/180
const axis=y=>new Vector3(0,y,0)
const rot=(v,a)=>v.clone().applyAxisAngle(X,a)

// Additional intersegment rotations relative to the moving neutral pose.
// The pelvis pitch is free. The two regional rotations sum at the shoulder.
export function bendShape(links,shoulder,L,T,f){
 const lumbar=L*(1-f),thoracic=T*(1-f)
 const add=[0,.45*lumbar,lumbar,lumbar+thoracic/3,lumbar+2*thoracic/3,lumbar+thoracic].map(x=>x*rad)
 const q=stackAngles(links,.12+.72*(1-f))
 const tail=shoulder.clone(),shift=axis(0)
 const delta=links.map(([y,z],i)=>{
  const link=new Vector3(0,y,z)
  tail.sub(link)
  shift.add(rot(link,q[i]+add[i])).sub(rot(link,q[i]))
  return shift.clone()
 })
 const offset=shift.add(rot(tail,add[5])).sub(tail)
 const trunk=axis(.32)
 ;[.1,.15,.25,0,.5].forEach((w,i)=>trunk.addScaledVector(delta[i],w))
 return {lumbar,thoracic,add,delta,offset,trunk,back:shoulder.clone().add(offset)}
}
const names=['L5/S1','L4/L5','T12/L1','T8/T9']
const tilt=5*rad
// Equivalent section model. All positions relative to the hip. The active
// resultant replaces individual fascicles here to avoid counting them twice.
export function discLoads(g,air){
 const {pitch,flex}=g
 const L=(flex?.lumbar??0)/40,T=(flex?.thoracic??0)/30
 const point=(y,i)=>rot(axis(y).add(flex?.delta[i]??axis(0)),pitch).z
 const bar=g.bar.z-g.hip.z
 const arm=.55*rot(axis(.504).add(flex?.offset??axis(0)),pitch).z+.45*bar
 let weight=g.contact.carried+mass.arms
 let first=g.contact.carried*bar+mass.arms*arm
 const rows=[]
 for(let i=3;i>=0;i--){
  const kg=mass.trunk*[.1,.15,.25,.5][i]
  first+=kg*point([.14,.21,.27,.414][i],i===3?4:i)
  weight+=kg
  const moment=gravity*(first-weight*point([.105,.16,.235,.30][i],i))
  const angle=pitch+(flex?.add[i]??0)
  const passive=[65,60,38,25][i]*[L,L,(L+T)/2,T][i]**2.4
  const pressure=air.pressure*10*Math.PI*.04251*[1,.85,.45,0][i]
  const active=moment-passive-pressure
  const ext=Math.max(0,active)/.06,antagonist=Math.max(0,-active)/.08
  const tension=passive/.045
  const compression=weight*gravity*Math.cos(angle)+ext*Math.cos(tilt)+tension+antagonist
  const shear=weight*gravity*Math.sin(angle)-ext*Math.sin(tilt)
  rows.unshift({name:names[i],moment,compression,shear,passive,tension,active,pressure})
 }
 return rows
}
