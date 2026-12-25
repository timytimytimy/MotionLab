import {soleOffset} from './sole.js'
import {grasp,assignAxial} from './grasp.js'
import {physics} from './physical.js'
import {shiftPair} from './paired-contact.js'
import {solveSupport} from '../../../packages/engine/support.js'
import {inertialLoads} from '../../../packages/engine/light/inverse.js'
import {connect as connectInverse} from '../../../packages/optimizer-clarabel/connect.js'
export {connectInverse}
import {recruit} from '../../../packages/optimizer-clarabel/recruit.js'
import {equilibrium} from './reactions.js'
import {segments} from './segments.js'

const sum=(a,b,k=1)=>a.map((v,i)=>v+k*b[i])
const neg=a=>a.map(v=>-v)
const zero=[0,0,0]
const opposite=c=>({...c,forceN:neg(c.forceN),coupleNm:neg(c.coupleNm??zero)})
const cross=(a,b)=>a.map((_,i)=>a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3])
const sides=['l','r']
// Correct the vertical and tangential grip resultants together. A line of
// point contacts cannot transmit torque around its axis. Return that couple
// explicitly rather than silently discarding the unmatched component.
function grips(support,p,bar,need,plate,frame){
 const contacts=support.onBar?.map(c=>({...c,forceN:c.forceN.slice()}))??
  sides.map((s,i)=>({id:'hand-'+s,point:sum(bar.position,[(i?-1:1)*p.grip/200,0,0]),forceN:zero}))
 const hands=contacts.filter(c=>c.id.startsWith('hand-'))
 const center=contacts.find(c=>c.id==='back')
 const residual=()=>equilibrium([opposite(need),plate,...contacts])
 const delta=neg(residual().forceN)
 const fraction=center?Math.max(0,Math.min(1,center.forceN[1]/(bar.massKg*physics.gravity||1))):0
 if(center)center.forceN=sum(center.forceN,delta,fraction)
 for(const h of hands)h.forceN=sum(h.forceN,delta,(1-fraction)/2)
 const u=sum(hands[0].point,hands[1].point,-1)
 const correction=cross(u,residual().momentNm).map(v=>v/Math.hypot(...u)**2)
 hands[0].forceN=sum(hands[0].forceN,correction)
 hands[1].forceN=sum(hands[1].forceN,correction,-1)
 // A pair of equal and opposite axial grip forces does not alter the
 // bar wrench. Minimize the squared shoulder, elbow and wrist moments of the
 // hand forces, with equal moment weights. This split is
 // a modelling assumption, never inferred from the vertical GRF.
 if(frame&&!p.effort?.spread&&(p.response?.roll||Math.abs(u[1])+Math.abs(u[2])<1e-7)){
  const axis=p.response?.roll?u.map(v=>v/Math.hypot(...u)):[1,0,0]
  let slope=0,curvature=0
  for(const [i,h] of hands.entries())for(const k of ['upper_arm','forearm','hand']){
   const r=sum(h.point,frame.joints[k+'_'+h.id.at(-1)].world,-1)
   const m=cross(r,h.forceN),a=cross(r,i?neg(axis):axis)
   slope+=a.reduce((s,v,j)=>s+v*m[j],0)
   curvature+=a.reduce((s,v)=>s+v*v,0)
  }
  const limit=frame.personal?.profile.gripN??physics.gripN
  // The null-space correction is collinear with the shaft. Intersect
  // both force balls before choosing the effort-minimizing shear.
  let lo=-limit,hi=limit
  const cap=frame.personal?.profile.gripN??physics.gripN
  for(const [i,h] of hands.entries()){
   const x=axis.reduce((a,v,j)=>a+v*h.forceN[j],0)*(i?-1:1)
   const r=Math.sqrt(Math.max(0,cap**2-Math.hypot(...h.forceN)**2+x*x))
   lo=Math.max(lo,-x-r)
   hi=Math.min(hi,-x+r)
  }
  // With no feasible interval, retain the required wrench for diagnosis.
  const axial=lo<=hi&&curvature>1e-12?Math.max(lo,Math.min(hi,-slope/curvature)):0
  hands[0].forceN=sum(hands[0].forceN,axis,axial)
  hands[1].forceN=sum(hands[1].forceN,axis,-axial)
 }
 const torque=neg(residual().momentNm).map(v=>v/2)
 for(const h of hands)h.coupleNm=torque
 if(bar.axialN!==undefined){
  const pair=assignAxial(contacts,bar.axialN)
  contacts.splice(0,contacts.length,...pair)
 }
 return {contacts,residual:residual()}
}

// Friction pyramid. Nonnegative edge weights on heel/toe patches and
// bench sites. Closest to a quasi-static prior, all six balance equations
// enforced. No equilibrium slack or fictitious pelvis actuator.
function supportSolve(f,support,target){
 if(!connectInverse())return {error:'三维支撑求解器未载入'}
 const sites=[]
 for(const c of support.contacts){
  if(c.id==='plates')continue
  if(!c.id.startsWith('foot-')||f.toe==null){sites.push(c);continue}
  const side=c.id.slice(-1),sgn=side==='l'?1:-1
  const [x,,z]=f.joints['foot_'+side].world
  const cs=Math.cos(f.toe),sn=Math.sin(f.toe)*sgn
  const size=f.personal?.scale.h??1
  for(const d of [physics.heel*size,physics.toe*size]){
   const t=Math.max(0,Math.min(1,((c.point[2]-z)/cs/size-physics.heel)/(physics.toe-physics.heel)))
   sites.push({id:c.id,point:[x+d*sn,0,z+d*cs],forceN:c.forceN.map(v=>v*(d<0?1-t:t))})
  }
 }
 const foot=solveSupport(sites,target,recruit,physics.friction)
 if(!foot.error||f.toe==null||!sites.every(c=>c.id.startsWith('foot-')))return foot
 // A turned foot can support a centre of pressure beyond the projected
 // centreline. Test the identical finite footprint used in recruitment.
 const corners=sites.flatMap(({id,point,forceN})=>{
  const offset=soleOffset(id,f.toe,f.personal?.scale.h??1)
  return [-1,1].map(sign=>({id,point:sum(point,offset,sign),forceN:forceN.map(x=>x/2)}))
 })
 const full=solveSupport(corners,target,recruit,physics.friction)
 if(full.error)return foot
 return {contacts:sites.map(({id,point},i)=>{
  const patches=full.contacts.slice(i*2,i*2+2)
  const forceN=sum(patches[0].forceN,patches[1].forceN)
  const coupleNm=patches.reduce((v,c)=>sum(v,cross(sum(c.point,point,-1),c.forceN)),zero)
  return {id,point,forceN,coupleNm,patches}
 })}
}

// A ground load transferred to the hands changes both grip reactions.
// Reconstruct them using the original shaft, axial constraints and inertia.
export function transferPlate(f,inv,load){
 const plate={...inv.plate,forceN:[0,Math.max(0,inv.plate.forceN[1]-load),0]}
 const grip=grips(f.simulation.support,{},f.equipment.bar,inv.needs.at(-1),plate,f)
 return {plate,grip,aggregate:equilibrium([...inv.needs,opposite(plate)])}
}

export function inverse(f,p,prev,next,dt,axial=false,task={},sampled){
 const support=f.simulation.support
 if(!support?.contacts||!f.joints.neck_01)return {error:'缺少全身支撑数据'}
 const parts=segments(f,p)
 const needs=sampled??inertialLoads(segments(prev,p),parts,segments(next,p),dt)
 const bar=f.equipment.bar
 const plate={id:'plates',point:[bar.position[0],0,bar.position[2]],forceN:[0,f.contact?.plateN??0,0]}
 // At liftoff, recompute the minimum preload for the dynamic COM.
 // A prescribed plate share based on a different segment model can put
 // the foot resultant behind the heel. Never increase the plate load.
 if(plate.forceN[1]>0&&!f.contact?.measured){
  const heel=physics.heel*Math.cos(f.toe)*(f.personal?.scale.h??1)+(f.personal?Math.min(...sides.map(s=>f.joints['foot_'+s].world[2])):0)
  const total=equilibrium(needs)
  if(plate.point[2]>heel){
   const maxPlate=(-heel*total.forceN[1]-total.momentNm[0])/(plate.point[2]-heel)
   plate.forceN[1]=Math.max(0,Math.min(plate.forceN[1],maxPlate))
  }
 }
 const grip=grips(support,p,bar,needs.at(-1),plate,axial?f:null)
 const aggregate=equilibrium([...needs,opposite(plate)])
 // Supine replay assumes the head rests on the pad. Subtract its
 // vertical support once, keeping the head in the neck cut and closure.
 const head=needs.find(c=>c.id==='neck_01')
 const pad=axial&&task.headPad?{id:'head',point:[head.point[0],physics.padY,head.point[2]],
  forceN:[0,Math.max(0,head.forceN[1]),0]}:null
 const feet=supportSolve(f,support,pad?equilibrium([...needs,opposite(plate),opposite(pad)]):aggregate)
 if(pad)feet.contacts?.push(pad)
 const result={engine:'Newton–Euler WASM',dt,needs,aggregate,plate,grip,contacts:feet.contacts}
 if(feet.error)return {...result,error:feet.error}
 if(p.pair){
  shiftPair(result,p.pair)
  if(feet.contacts.some(c=>Math.abs(c.forceN[0])+Math.abs(c.forceN[2])>physics.friction*c.forceN[1]+1e-5))return {...result,error:'接触摩擦上限'}
  grip.residual=equilibrium([opposite(needs.at(-1)),plate,...grip.contacts])
 }
 return recut(f,result)
}

// All proposed contact distributions are checked again after optimization.
export function recut(f,result,linearize=false){
 const {needs,grip,plate}=result,feet=result
 const pad=feet.contacts.find(c=>c.id==='head')
 const loads=Object.fromEntries(needs.map(c=>[c.id,opposite(c)]))
 grip.residual=equilibrium([opposite(needs.at(-1)),plate,...grip.contacts])
 grip.internal={...grasp(grip.contacts),source:f.equipment.bar.axialN===undefined?'estimated':'provided'}
 if(!linearize&&f.equipment.bar.axialN!==undefined&&Math.abs(grip.internal.axialN-f.equipment.bar.axialN)>1e-5)
  return {...result,error:'沿杠内力与输入不符'}
 const residual=equilibrium([...Object.values(loads),plate,...feet.contacts])
 result.residual=residual
 if(!linearize&&(!residual.balanced||!grip.residual.balanced))return {...result,error:'三维平衡残差超限'}
 const rows={}
 const cut=(key,chain)=>{
  const at=f.joints[key].world
  const r=equilibrium(chain.map(c=>({...c,point:sum(c.point,at,-1)})))
  // Internal proximal wrench acting on the selected distal free body.
  rows[key]={forceN:neg(r.forceN),momentNm:neg(r.momentNm),force:r.errorN,moment:r.errorNm}
 }
 const arms=[],legs=[]
 for(const s of sides){
  const arm=[opposite(grip.contacts.find(c=>c.id==='hand-'+s))]
  const leg=feet.contacts.filter(c=>c.id==='foot-'+s)
  for(const k of ['hand','forearm','upper_arm','scapula','clavicle']){
   const name=k+'_'+s
   if(loads[name])arm.push(loads[name])
   cut(name,arm)
  }
  for(const k of ['foot','shin','thigh']){
   const name=k+'_'+s
   if(k==='shin')leg.push(loads['knee_'+s])
   leg.push(loads[name])
   cut(name,leg)
  }
  const hip=f.joints['thigh_'+s].world,knee=f.joints['shin_'+s].world,ankle=f.joints['foot_'+s].world
  const u=sum(knee,hip,-1),v=sum(ankle,knee,-1),axis=cross(u,v)
  const len=Math.hypot(...axis),row=rows['shin_'+s]
  if(len>.01*Math.hypot(...u)*Math.hypot(...v)){
   row.extensionNm=-row.momentNm.reduce((a,x,i)=>a+x*axis[i],0)/len
  }
  arms.push(...arm);legs.push(...leg)
 }
 const trunk=[loads.neck_01,...(pad?[pad]:[])]
 cut('neck_01',trunk)
 trunk.push(...arms,...grip.contacts.filter(c=>c.id==='back').map(opposite))
 for(let j=5;j>0;j--){
  const k='spine_0'+j
  // The bench back support acts under the shoulder, on the same side
  // of the upper thoracic cut as the arm loads.
  if(j===5)trunk.push(...feet.contacts.filter(c=>c.id.startsWith('back-')))
  trunk.push(loads[k])
  cut(k,trunk)
 }
 const closure=equilibrium([...trunk,loads.pelvis,...legs,...feet.contacts.filter(c=>c.id.startsWith('pelvis-'))])
 if(!linearize&&!closure.balanced)return {...result,error:'人体分段受力未闭合'}
 return {...result,rows,closure}
}
