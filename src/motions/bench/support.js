import {Vector3} from 'three'
import {distal,bodyProfile as m} from '../../biomechanics/human/body.js'
import {verticalSupports,gravityLoads,barSupport} from '../../biomechanics/human/reactions.js'

// Diagnostic only. Surface positions use the bench and floor from equipment.
// No leg drive, prescribed arch, pooled arms. No added load on either hand.
export function benchSupport(frame,chains){
 const joint=id=>new Vector3(...frame.joints[id].world)
 const shoulder=joint('upper_arm_l').lerp(joint('upper_arm_r'),.5)
 const hip=joint('thigh_l').lerp(joint('thigh_r'),.5)
 const bar=frame.equipment.bar
 const body=[[m.pelvis,hip],[m.trunk,joint('spine_04')],
  [m.arms,shoulder.clone().lerp(new Vector3(...bar.position),.45)]]
 const sites=[]
 for(const s of ['l','r']){
  const H=joint('thigh_'+s),K=joint('shin_'+s),A=joint('foot_'+s)
  const foot=A.clone().lerp(joint('toes_'+s),.5)
  body.push(...distal({H,K,A},foot))
  const x=s==='l' ? .09 : -.09
  sites.push({id:'back-'+s,point:[x,-.001,shoulder.z],weight:1},
   {id:'pelvis-'+s,point:[x,-.001,hip.z],weight:1},
   {id:'foot-'+s,point:[foot.x,-.376,foot.z],weight:1})
 }
 // The effort control represents an off-centre load on a level bar.
 const loads=gravityLoads(body,bar)
 const hands=['l','r'].map(s=>{
  const c=chains[s].contacts[0]
  return {id:"hand-"+s,point:c.point,forceN:c.forceN.map(v=>-v)}
 })
 return {body:body.map(([kg,p])=>[kg,p.toArray()]),...verticalSupports(loads,sites),...barSupport(bar,hands),assumed:true}
}
