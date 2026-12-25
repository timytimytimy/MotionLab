import {contact} from '../../biomechanics/human/contacts.js'
import {rad,massKg} from './geometry.js'

// Equivalent hand/back split and V62 upper muscle projection, after dynamics.
// These estimates are never applied back to the rigid bodies.
// Map equal and opposite reactions into the precomputed OpenSim frame.
// OpenSim anterior/up correspond to world Z/Y rotated with the torso.
// Retain the existing 1% per-scapula transfer assumption.
export function shoulderWrench(r,pitch){
 const reaction=([,y,z])=>[Math.sin(pitch)*y-Math.cos(pitch)*z,-Math.cos(pitch)*y-Math.sin(pitch)*z]
 const hand=reaction(r.hands[0].forceN),patch=reaction(r.patch.forceN).map(x=>x*.01)
 const c=Math.cos(r.localAngle),s=Math.sin(r.localAngle)
 const dx=s*r.a+c*r.travel,dy=c*r.a-s*r.travel
 return {hand,patch,moment:r.torque+dx*hand[1]-dy*hand[0]}
}
export function dynamicUpper({contactState,query,neutral,leg,pitch,gas,drive,r,rack,arm,fail,source}){
 const load=contactState?{hand:contactState.hands[0].forceN[1],back:contactState.patch.forceN[1],closed:true,
   compression:-contactState.a,deflection:contactState.travel,gap:0}:contact({weight:massKg*(9.81+rack.ay)})
 if(!load.closed)fail('杠背失去接触')
 const direction=({az,ay},scale)=>{
  const c=Math.cos(pitch),s=Math.sin(pitch)
  return [(s*(9.81+ay)-c*az)/scale,(-c*(9.81+ay)-s*az)/scale,0]
 }
 const upper=query({...neutral,pitch:pitch/rad,pressure:gas.pressure,ab:.15-.25*r,
  shoulder:true,wrench:contactState?shoulderWrench(contactState,pitch):undefined,hand:load.hand,patch:load.back*.01,
  armGravity:direction(arm,9.81),barGravity:direction(rack,9.81+rack.ay)})
 if(!upper?.core||!upper.arm||!(upper.drive>0))fail(contactState?'当前稳杠力超出肩臂或躯干求解范围，请减小承托坡度':'肩臂或躯干无解')
 const core=upper.core.slice()
 for(const j of [0,5])core[j]*=drive/upper.drive
 const upperForces=[...core.slice(0,5),...upper.arm]
 const result={...leg,upperForces,sums:[...leg.sums,...upperForces],mf:core[5],backDrive:drive,backCap:1,
  link:{load,air:gas},hasArm:true,upperSource:source}
 return {result,load}
}
