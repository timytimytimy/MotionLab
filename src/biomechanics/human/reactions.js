import {equilibrium} from '../../../packages/engine/equilibrium.js'
export {equilibrium,verticalSupports} from '../../../packages/engine/equilibrium.js'

export function gravityLoads(body,bar){
 return [...body.map(([kg,p],i)=>({id:'mass-'+i,point:p.toArray(),forceN:[0,-kg*9.81,0]})),
  {id:'bar',point:bar.centerOfMass??bar.position,forceN:[0,-bar.massKg*9.81,0]}]
}
export function stanceReport(frame,chains,p,options){
 const {body,plateN,friction}=frame.contact,bar=frame.equipment.bar
 const contacts=['l','r'].map(s=>{
  const {point,forceN}=frame.support[s].contacts[0]
  return {id:'foot-'+s,point,forceN,marginN:friction*forceN[1]-Math.hypot(forceN[0],forceN[2])}
 })
 if(plateN>0)contacts.push({id:'plates',point:[bar.position[0],0,bar.position[2]],forceN:[0,plateN,0]})
 const {l,r}=frame.simulation.recruitment
 const load=l?.link?.load
 const hand=l?.pull?.hand??load?.hand??(l?.hasArm||options.motor&&options.task?.backContact?(options.hand??0):undefined)
 const report={contacts,residual:equilibrium([...gravityLoads(body,bar),...contacts])}
 if(Number.isFinite(hand)&&Number.isFinite(p.grip)){
  const [x,y,z]=bar.position
  const hands=['l','r'].map((s,i)=>({id:'hand-'+s,point:[x+(i?-1:1)*p.grip/200,y,z],
   forceN:[0,i?(r?.pull?.hand??hand):hand,0]}))
  Object.assign(report,barSupport(bar,hands,load?.back??(l?.pull?0:bar.massKg*9.81-2*hand),plateN))
 }
 return report
}

// Keep internal equipment exchanges separate from the system free body.
// Equal and opposite forces cancel in the combined human + equipment solve.
export function barSupport(bar,hands,backN=0,plateN=0){
 const applied=hands.map(({id,point,forceN})=>({id,point,forceN}))
 if(backN)applied.push({id:'back',point:bar.position,forceN:[0,backN,0]})
 const loads=[...applied,...gravityLoads([],bar)]
 if(plateN)loads.push({point:bar.position,forceN:[0,plateN,0]})
 return {onBar:applied,barResidual:equilibrium(loads)}
}
