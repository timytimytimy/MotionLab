import {Vector3} from 'three'
import {stackAngles} from './stack.js'
const X=new Vector3(1,0,0),rad=Math.PI/180
const axis=y=>new Vector3(0,y,0)
const rot=(v,a)=>v.clone().applyAxisAngle(X,a)

// Additional intersegment rotations relative to the moving neutral pose.
// The pelvis pitch is free. The two regional rotations sum at the shoulder.
export function bendShape(links,shoulder,L,T,f,neutral=.12+.72*(1-f)){
 const lumbar=L*(1-f),thoracic=T*(1-f)
 const add=[0,.45*lumbar,lumbar,lumbar+thoracic/3,lumbar+2*thoracic/3,lumbar+thoracic].map(x=>x*rad)
 const q=stackAngles(links,neutral)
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
 return {lumbar,thoracic,neutral,add,delta,offset,trunk,back:shoulder.clone().add(offset)}
}
