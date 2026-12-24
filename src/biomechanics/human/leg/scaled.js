import extended from './elbow-range.json' with {type:'json'}
import {longHeadRadius,lateralTrochlea} from '../physical.js'
import {fibers} from './fiber.js'
import {geometry,landmarks} from './geometry.js'
import {section} from '../../../../packages/engine/paths.js'
import table from './scaling.json' with {type:'json'}
import atlas from './physiology.json' with {type:'json'}
if(table.source!==atlas.sha256)throw Error('个体路径数据版本不匹配')
// Scoped to the compiled person. The cache key includes the
// anatomical dimensions and all coordinates, never the action or phase.
const cells=new WeakMap()
export function scaledLeg(leg,q,s){
 const bounds=[[-20,155],[-50,20],[0,140],[-20,50]]
 leg.limited=[]
 const x=q.map((v,i)=>{
  const [a,b]=bounds[i]
  if(v<a-1e-6||v>b+1e-6)leg.limited.push(atlas.axes[i])
  return Math.min(b,Math.max(a,v))
 })
 const key=[...x,s.thigh,s.hip,s.shin,s.h].join(',')
 let cell=cells.get(s)
 if(!cell){cell=new Map();cells.set(s,cell)}
 if(!cell.has(key)){
  if(cell.size>=128)cell.delete(cell.keys().next().value)
  cell.set(key,geometry(x,s))
 }
 const paths=cell.get(key),points={}
 let j=0
 for(const {names} of atlas.blocks)for(const name of names){
  const v=paths[name]
  if(v.seam||!v.settled)leg.limited.push(name+'.branch')
  leg.arms[j]=v.arms.slice()
  leg.pathLengths[j++]=v.length
  points[name]=landmarks(name,s)
 }
 return {points,paths,ratios:fibers(leg,s)}
}
const rad=Math.PI/180
export function nativeElbowPaths(angle,s){
 const data=angle>130?extended:table
 const offset=angle>130?130:0
 const d=[s.shoulder-s.upper,s.lower-s.upper,s.h-s.upper]
 return [0,1,2].map(j=>{
  const sample=n=>[(n*5+offset)*rad,...[0,1].map(k=>(s.upper*data.elbow[n][j][k]+d.reduce((a,x,i)=>a+x*data.grad[i][n][j][k],0))*1e-6)]
  const a=Math.max(0,Math.min((data.elbow.length-1)*5,angle-offset)),n=Math.min(data.elbow.length-2,Math.floor(a/5))
  const v=section([sample(n),sample(n+1)],(a+offset)*rad)
  return [v.length,v.arm]
 })
}

// The two-point TRIlong chord in the shoulder file crosses the flexion
// axis. Preserve its neutral length and route the distal component over
// the same posterior pulley used by the whole-body actuator.
// An anterior cylindrical obstacle lifts each native biceps chord until
// its first tangent. Join length AND slope, not a clamp on torque.
const pulleys=new WeakMap()
function elbowRoutes(s){
 const key=[s.h,s.upper,s.lower,s.shoulder].join(',')
 if(pulleys.get(s)?.key===key)return pulleys.get(s)
 const radius=lateralTrochlea*s.upper
 const flexors=[0,1].map(j=>{
  let lo=0,hi=0
  while(hi<130&&nativeElbowPaths(hi,s)[j][1]<radius)hi+=5
  if(nativeElbowPaths(hi,s)[j][1]<radius)throw RangeError('肘部绕行无切点')
  lo=Math.max(0,hi-5)
  for(let n=0;n<36;n++){
   const t=(lo+hi)/2
   if(nativeElbowPaths(t,s)[j][1]<radius)lo=t
   else hi=t
  }
  return {angle:hi,length:nativeElbowPaths(hi,s)[j][0],radius}
 })
 const result={key,flexors,extensor:nativeElbowPaths(0,s)[2][0]}
 pulleys.set(s,result)
 return result
}
export function elbowPaths(angle,s){
 if(angle<-.001||angle>160.001)throw RangeError('肘角超出几何范围')
 const {flexors,extensor}=elbowRoutes(s)
 const v=nativeElbowPaths(angle,s)
 flexors.forEach((p,j)=>{
  if(angle<p.angle)v[j]=[p.length+p.radius*(p.angle-angle)*rad,p.radius]
 })
 const r=longHeadRadius*s.lower
 v[2]=[extensor+r*angle*rad,-r]
 return v
}
