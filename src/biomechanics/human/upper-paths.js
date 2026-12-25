import {humeralStation} from './shoulder-frame.js'
import {Quaternion,Vector3} from 'three'
import {headPath,ballRadius} from './socket.js'
import {add,sub,dot,mul,cross,unit,norm} from '../../../packages/engine/motor.js'
import {elbowPaths} from './leg/scaled.js'
import cuff from './cuff.json' with {type:'json'}
const labels={supraspinatus:'冈上肌',infraspinatus:'冈下肌',subscapularis:'肩胛下肌',teres_minor:'小圆肌'}
const rotate=(v,q)=>new Vector3(...v).applyQuaternion(q).toArray()
// The source scapular origins are in its reference thorax frame, X
// anterior, Y up, Z lateral. Editor bind coordinates are X left, Y up.
export function cuffPaths(joints,s,scale,hum,anterior,lateral,delta=[0,0,0]){
 const side=s==='l'?1:-1
 const scap=new Quaternion(...joints['scapula_'+s].orientation)
 return Object.entries(cuff).flatMap(([group,rows])=>rows.map(([id,F,[x,y,z],[a,b,c],opt])=>{
  const origin=sub(mul(rotate([side*z,y,x],scap),scale.shoulder),delta)
  const insert=mul(humeralStation([a,b,c],hum,anterior,lateral),scale.upper)
  const radius=Math.min(ballRadius*scale.shoulder,norm(insert),norm(origin))
  const route=headPath(origin,insert,radius)
  return {id,group,label:labels[group],origin,insert,F,opt,...route,arm:cross(insert,route.pull)}
 }))
}
export function elbowGeometry(angle,scale){
 const t=Math.min(160,angle),q=t*Math.PI/180
 const paths=elbowPaths(t,scale)
 const names=['biceps_brachii_long','biceps_brachii_short','triceps_long','brachialis','triceps_lateral','brachioradialis']
 const values=[...paths,...[[.18,.028],[.24,-.021],[.28,.047]].map(([l,r])=>[(l-q*r)*scale.lower,r*scale.lower])]
 return Object.fromEntries(names.map((name,i)=>{
  const [length,arm]=values[i]
  return [name,{length,arm,limited:angle>160.001}]
 }))
}
// Constant-radius wrist tendon guides. Local rotation vector gives two
// excursion coordinates. Differentiate its logarithm with respect to a
// left world rotation to obtain instantaneous, work-conjugate arms.
export function wristPaths(rotation,fore,axis,side,scale){
 const basis=[mul(cross(axis,fore),side),axis]
 const v=[rotation.x,rotation.y,rotation.z]
 const theta=2*Math.atan2(norm(v),Math.abs(rotation.w))
 const phi=mul(unit(v),rotation.w<0?-theta:theta)
 const a=theta<1e-4?1/12:(1-.5*theta/Math.tan(.5*theta))/(theta*theta)
 const stations=[
  ['flexor_carpi_radialis',.014,.011,550],['flexor_carpi_ulnaris',.015,-.014,650],
  ['extensor_carpi_radialis',-.012,.013,750],['extensor_carpi_ulnaris',-.013,-.012,500],
  ['finger_flexors',.016,0,1050],['extensor_digitorum',-.012,0,450]]
 return stations.map(([name,r,d,cap])=>{
  const guide=mul(add(mul(basis[0],r),basis[1],d),scale.h)
  const arm=add(add(guide,cross(phi,guide),.5),cross(phi,cross(phi,guide)),a)
  const length=.24*scale.lower+.06*scale.h-dot(guide,phi)
  const offset=cross(mul(fore,-1),arm)
  return {name,cap,length,arms:basis.map(v=>dot(v,arm)),pull:mul(fore,-1),
   points:[['guide',...add(offset,fore,-.24*scale.lower)],['exit',...add(offset,fore,.06*scale.h)]]}
 })
}
export function wristRotation(joints,s){
 const w=joints['hand_'+s]
 const p=new Quaternion(...joints[w.parent].orientation)
 return new Quaternion(...w.orientation).multiply(p.invert()).normalize()
}
