import {twoSupports} from '../../simulation/contacts.js'
import {resolveLoads} from '../../simulation/kernel.js'
import {Vector3} from 'three'

export const rad=Math.PI/180
export const sides=['l','r']
export const massKg=100
export const position=(...args)=>new Vector3(...args)
export const lateral=s=>s==='l'?1:-1
const X=position(1,0,0)

// Static, bar-only equilibrium. Each vertical reaction lies on a foot axis.
export function supports(half,toe,pitch,bar,joints){
 const z=bar.z
 const span=2*(half+z*Math.tan(toe))
 const forces=twoSupports({spanM:span,centerM:bar.x,weightN:massKg*9.81})
 const legs={},loads={}
 for(const side of sides){
  const s=lateral(side)
  const {H,K,A}=joints[side]
  const cop=position(s*span/2,0,z)
  const forceN=[0,-(s===1?forces.positive:forces.negative)[1],0]
  const points={hip:H.toArray(),knee:K.toArray(),ankle:A.toArray()}
  loads[side]={points,contacts:[{path:Object.keys(points),point:cop.toArray(),forceN,source:'bar-only-static-support'}]}
  const femur=H.clone().sub(K),tibia=K.clone().sub(A)
  legs[side]={H,K,A,cop,share:forceN[1]/(massKg*9.81)*100,
    kneeAngle:femur.angleTo(tibia)/rad,
    hipAngle:femur.angleTo(position(0,1,0).applyAxisAngle(X,pitch))/rad,
    shinAngle:Math.atan2(tibia.z,tibia.y)/rad}
 }
 return {legs,loads}
}
export function measures(g){
 const result={pitch:g.pitch/rad,height:g.bar.y*100,left:g.legs.l.share}
 for(const s of sides){
  const leg=g.legs[s],chain=resolveLoads(g.loads[s])
  result[s]={hipAngle:leg.hipAngle,kneeAngle:leg.kneeAngle,shinAngle:leg.shinAngle}
  // Only the sagittal component, not the norm of the full 3D vector.
  for(const key of ['hip','knee','ankle'])result[s][key]=Math.abs(chain.momentsNm[key][0])
 }
 return result
}
