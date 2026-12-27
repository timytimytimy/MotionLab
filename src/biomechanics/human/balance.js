import {physics} from './physical.js'
import {Vector3} from 'three'
import {gravity as g,upright} from './body.js'
const sides=['l','r'],lateral=s=>s==='l'?1:-1,V=(...a)=>new Vector3(...a)

// Stance with parallel ground normals, common sagittal COP. Optional
// handover from a floor-supported load. Opposing lateral shear is a prior.
export function standing({hip,bar,pitch,toe,joints,massKg,transfer=1,friction=physics.friction,footScale=1,
 shearPrior=false,bodyScale=1,hand=bar,profile,flex,spine,torsoScale=1}){
 if(![massKg,transfer,friction,bodyScale].every(Number.isFinite)||massKg<0||bodyScale<0||
   transfer<0||transfer>1||friction<0)throw RangeError('支撑参数无效')
 const {legs,body}=upright({hip,pitch,toe,joints,hand,flex,spine,torsoScale},profile)
 if(bodyScale!==1)for(const part of body)part[0]*=bodyScale
 const bodyKg=body.reduce((n,[m])=>n+m,0),loads={}
 const first=body.reduce((sum,[kg,p])=>sum.addScaledVector(p,kg),V())
 // Where unloaded posture would tip behind the heel, begin with the minimum
 // hand preload. The plates carry the rest until the lift-off event.
 const rear=physics.heel*footScale,front=physics.toe*footScale
 const heel=rear*Math.cos(toe)
 const preload=transfer===1||first.z>=bodyKg*heel?0:
  bar.z>heel?(bodyKg*heel-first.z)/(bar.z-heel):Infinity
 const carried=preload+(massKg-preload)*transfer
 if(!Number.isFinite(carried)||bodyKg+carried<=0)throw RangeError('支撑不可达')
 const total=bodyKg+carried
 const {x,z}=first.addScaledVector(bar,carried).divideScalar(total)
 const along=Math.min(front,z/Math.cos(toe))
 const medial=z>front*Math.cos(toe)?(z-front*Math.cos(toe))/Math.sin(toe):0
 const span=joints.l.A.x+along*Math.sin(toe)-medial*Math.cos(toe)
 if(!Number.isFinite(span)||span<=0||preload>massKg||medial>.045+1e-8||along<rear-1e-8||Math.abs(x)>=span)throw RangeError('支撑点超出足底')
 const weight=total*g
 let numerator=0,denominator=0
 for(const side of sides){
  const s=lateral(side),leg=legs[side]
  leg.share=50*(1+s*x/span)
  const F=leg.share*weight/100
  // Equal and opposite shear. Minimize squared frontal GRF moments at
  // hip/knee plus a shear penalty scaled by hip height. No AP acceleration.
  for(const J of [leg.H,leg.K]){
   numerator+=J.y*(span-s*J.x)*F
   denominator+=J.y**2+(.85*leg.H.y)**2
  }
 }
 const shear=shearPrior?Math.max(0,Math.min(numerator/denominator,friction*weight*Math.min(legs.l.share,legs.r.share)/100)):0
 for(const side of sides){
  const s=lateral(side),leg=legs[side],{H,K,A,parts}=leg
  leg.cop=V(s*span,0,z)
  const points={hip:H.toArray(),knee:K.toArray(),ankle:A.toArray()}
  const path=Object.keys(points)
  const contacts=[{path,point:leg.cop.toArray(),forceN:[-s*shear,weight*leg.share/100,0],source:'foot'}]
  // Bottom-up free bodies. Proximal weights already enter through GRF.
  parts.forEach(([kg,p],i)=>contacts.push({point:p.toArray(),forceN:[0,-kg*g,0],
   path:path.slice(0,[3,2,2,1][i]),source:'segment'}))
  loads[side]={points,contacts}
 }
 return {legs,loads,contact:{carried,plateN:g*(massKg-carried),shear,along,medial,weight,body,bodyKg,friction}}
}
