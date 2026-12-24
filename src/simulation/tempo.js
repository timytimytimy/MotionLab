import {physics as P} from '../biomechanics/human/physical.js'
import {equilibrium} from '../biomechanics/human/reactions.js'
import {sampleLoads} from './timeline.js'

// Only for generating examples with two planted feet on one plane.
// Time dilation by s multiplies all inertial terms by 1/s². Test each
// supporting half-plane of the sole polygon, never clamp an observed CoP.
export function planTempo(rows){
 let factor=1,critical
 for(const [i,{f,parts}] of rows.entries()){
  const points=['l','r'].flatMap(s=>{
   const [x,,z]=f.joints['foot_'+s].world
   return [P.heel,P.toe].map(d=>{
    const a=d*f.personal.scale.h
    return [x+a*Math.sin(f.toe)*(s==='l'?1:-1),z+a*Math.cos(f.toe)]
   })
  })
  const weight=equilibrium(parts.map(p=>({point:p.pos,forceN:[0,p.m*P.gravity,0]})))
  const demand=equilibrium(sampleLoads(rows,i))
  for(const [j,[x,z]] of points.entries())for(const [a,b] of points.slice(j+1)){
   const dx=a-x,dz=b-z
   const side=points.map(([u,v])=>dx*(v-z)-dz*(u-x))
   const sign=Math.min(...side)>=-1e-10?1:Math.max(...side)<=1e-10?-1:0
   if(!sign)continue
   const margin=({forceN:[,y],momentNm:[mx,,mz]})=>sign*(dx*(-mx-z*y)-dz*(mz-x*y))
   const m=margin(weight),d=margin(demand)
   if(d>=-1e-8||m<=1e-8)continue
   const gap=Math.min(P.gapM*Math.hypot(dx,dz),.5*m/weight.forceN[1])
   const required=Math.sqrt(1-(d-gap*demand.forceN[1])/(m-gap*weight.forceN[1]))
   if(required>factor){
    factor=required
    critical={frame:i,unscaledCoP:[demand.momentNm[2]/demand.forceN[1],-demand.momentNm[0]/demand.forceN[1]]}
   }
  }
 }
 if(critical)return {factor:factor*(1+1e-6),...critical,seconds:rows.at(-1).seconds,reason:'support-polygon'}
}
