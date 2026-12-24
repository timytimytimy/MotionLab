import {Quaternion,Vector3} from 'three'
import {inertialLoads} from '../../packages/engine/light/inverse.js'

// Local quadratic in R³ and in the rotation tangent space at the current
// sample. Use a one-sided stencil at the two ends; never close the loop.
export function sampleLoads(rows,i){
 const k=Math.max(1,Math.min(rows.length-2,i))
 const three=rows.slice(k-1,k+2)
 const now=rows[i],times=three.map(r=>r.seconds-now.seconds)
 const dt=Math.min(times[1]-times[0],times[2]-times[1])
 const weights=t=>times.map((a,j)=>times.reduce((x,b,l)=>j===l?x:x*(t-b)/(a-b),1))
 const left=weights(-dt),right=weights(dt)
 const prev=[],next=[]
 for(const [j,part] of now.parts.entries()){
  const basis=new Quaternion(...part.q),inv=basis.clone().invert()
  const samples=three.map(r=>{
   const {pos,q}=r.parts[j]
   const rel=new Quaternion(...q).multiply(inv)
   const v=new Vector3(rel.x,rel.y,rel.z)
   const angle=2*Math.atan2(v.length(),Math.abs(rel.w))
   return {pos,rot:v.normalize().multiplyScalar(rel.w<0?-angle:angle)}
  })
  for(const [list,w] of [[prev,left],[next,right]]){
   const rot=new Vector3(),pos=[0,0,0]
   samples.forEach((v,a)=>{
    rot.addScaledVector(v.rot,w[a])
    for(let b=0;b<3;b++)pos[b]+=v.pos[b]*w[a]
   })
   const angle=rot.length()
   const q=new Quaternion().setFromAxisAngle(rot.normalize(),angle).multiply(basis)
   list.push({...part,pos,q:q.toArray()})
  }
 }
 return inertialLoads(prev,now.parts,next,dt)
}
