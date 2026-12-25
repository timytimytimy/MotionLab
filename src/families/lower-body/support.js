import {standing} from '../../biomechanics/human/balance.js'
import {resolveLoads} from '../../simulation/kernel.js'
import {Vector3} from 'three'

export const rad=Math.PI/180
export const sides=['l','r']
export const massKg=100
export const position=(...args)=>new Vector3(...args)
export const lateral=s=>s==='l'?1:-1
const X=position(1,0,0)

export function supports(hip,toe,pitch,bar,joints,options={}){
 const result=standing({hip,toe,pitch,bar,joints,massKg,...options})
 for(const side of sides){
  const {H,K,A}=joints[side]
  const femur=H.clone().sub(K),tibia=K.clone().sub(A)
  Object.assign(result.legs[side],{
    kneeAngle:femur.angleTo(tibia)/rad,
    hipAngle:femur.angleTo(position(0,1,0).applyAxisAngle(X,pitch))/rad,
    shinAngle:Math.atan2(tibia.z,tibia.y)/rad})
 }
 return result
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
