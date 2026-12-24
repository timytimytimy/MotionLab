import {contact} from '../../biomechanics/human/contacts.js'
import {rad,massKg} from './geometry.js'

// Equivalent hand/back split and V62 upper muscle projection, after dynamics.
// These estimates are never applied back to the rigid bodies.
export function dynamicUpper({query,neutral,leg,pitch,gas,drive,r,rack,arm,fail,source}){
 const load=contact({weight:massKg*(9.81+rack.ay)})
 if(!load.closed)fail('杠背失去接触')
 const direction=({az,ay},scale)=>{
  const c=Math.cos(pitch),s=Math.sin(pitch)
  return [(s*(9.81+ay)-c*az)/scale,(-c*(9.81+ay)-s*az)/scale,0]
 }
 const upper=query({...neutral,pitch:pitch/rad,pressure:gas.pressure,ab:.15-.25*r,
  shoulder:true,hand:load.hand,patch:load.back*.01,
  armGravity:direction(arm,9.81),barGravity:direction(rack,9.81+rack.ay)})
 if(!upper?.core||!upper.arm||!(upper.drive>0))fail('肩臂或躯干无解')
 const core=upper.core.slice()
 for(const j of [0,5])core[j]*=drive/upper.drive
 const upperForces=[...core.slice(0,5),...upper.arm]
 const result={...leg,upperForces,sums:[...leg.sums,...upperForces],mf:core[5],backDrive:drive,backCap:1,
  link:{load,air:gas},hasArm:true,upperSource:source}
 return {result,load}
}
