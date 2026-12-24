import {inertialLoads} from './wasm/inverse.js'
import {initSync} from '../../vendor/opensim/clarabel.mjs'
import {recruit} from './wasm/recruit.js'
import {equilibrium} from './reactions.js'
import {segments} from './segments.js'

const sum=(a,b,k=1)=>a.map((v,i)=>v+k*b[i])
const neg=a=>a.map(v=>-v)
const zero=[0,0,0]
const opposite=c=>({...c,forceN:neg(c.forceN),coupleNm:neg(c.coupleNm??zero)})
const flat=r=>[...r.forceN,...r.momentNm]
const cross=(a,b)=>a.map((_,i)=>a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3])
const sides=['l','r']
let ready=false
export function connectInverse(bytes){
 if(ready)return
 if(!bytes&&typeof STATIC_WASM!=='undefined')bytes=Uint8Array.from(atob(STATIC_WASM),c=>c.charCodeAt(0))
 if(bytes){initSync({module:bytes});ready=true}
}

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
 const fraction=center?Math.max(0,Math.min(1,center.forceN[1]/(bar.massKg*9.81||1))):0
 if(center)center.forceN=sum(center.forceN,delta,fraction)
 for(const h of hands)h.forceN=sum(h.forceN,delta,(1-fraction)/2)
 const u=sum(hands[0].point,hands[1].point,-1)
 const correction=cross(u,residual().momentNm).map(v=>v/Math.hypot(...u)**2)
 hands[0].forceN=sum(hands[0].forceN,correction)
 hands[1].forceN=sum(hands[1].forceN,correction,-1)
 // A pair of equal and opposite axial grip forces does not alter the
 // bar wrench. Minimize the squared shoulder, elbow and wrist moments of the
 // hand forces, with a regularizer on the axial force. This split is
 // a modelling assumption, never inferred from the vertical GRF.
 if(frame&&!p.effort?.spread&&Math.abs(u[1])+Math.abs(u[2])<1e-7){
  let slope=0,curvature=.25**2
  for(const [i,h] of hands.entries())for(const k of ['upper_arm','forearm','hand']){
   const r=sum(h.point,frame.joints[k+'_'+h.id.at(-1)].world,-1)
   const m=cross(r,h.forceN),a=cross(r,[i?-1:1,0,0])
   const weight=k==='hand'?16:1
   slope+=weight*a.reduce((s,v,j)=>s+v*m[j],0)
   curvature+=weight*a.reduce((s,v)=>s+v*v,0)
  }
  const limit=.25*Math.min(...hands.map(h=>Math.abs(h.forceN[1])))
  const axial=Math.max(-limit,Math.min(limit,-slope/curvature))
  hands[0].forceN[0]+=axial
  hands[1].forceN[0]-=axial
 }
 const torque=neg(residual().momentNm).map(v=>v/2)
 for(const h of hands)h.coupleNm=torque
 return {contacts,residual:residual()}
}

// Friction pyramid. Nonnegative edge weights on heel/toe patches and
// bench sites. Closest to a quasi-static prior, all six balance equations
// enforced. No equilibrium slack or fictitious pelvis actuator.
function supportSolve(f,support,target){
 connectInverse()
 if(!ready)return {error:'三维支撑求解器未载入'}
 const sites=[]
 for(const c of support.contacts){
  if(c.id==='plates')continue
  if(!c.id.startsWith('foot-')||f.toe==null){sites.push(c);continue}
  const side=c.id.slice(-1),sgn=side==='l'?1:-1
  const [x,,z]=f.joints['foot_'+side].world
  const cs=Math.cos(f.toe),sn=Math.sin(f.toe)*sgn
  for(const d of [-.065,.185]){
   const t=Math.max(0,Math.min(1,((c.point[2]-z)/cs+.065)/.25))
   sites.push({id:c.id,point:[x+d*sn,0,z+d*cs],forceN:c.forceN.map(v=>v*(d<0?1-t:t))})
  }
 }
 if(!sites.length)return {error:'缺少接触点'}
 const E=Array.from({length:6},()=>[]),gradient=[],directions=[]
 for(const {point,forceN:[fx,fy,fz]} of sites){
  const mu=.5
  for(const [x,z] of [[1,0],[-1,0],[0,1],[0,-1]]){
   const dir=[x*mu,1,z*mu]
   directions.push(dir)
   const col=dir.concat(cross(point,dir))
   E.forEach((r,i)=>r.push(col[i]))
   gradient.push(-2*(fy/4+(x*fx+z*fz)/(2*mu))/5000)
  }
 }
 const r=recruit({E,b:flat(target).map(x=>x/5000),gradient,capacity:gradient.map(()=>5000),R:[],bias:[]})
 if(!r.y)return {error:'接触约束无解，请检查轨迹与支撑范围'}
 const contacts=sites.map(({point,id},i)=>({point,id,forceN:r.y.slice(i*4,i*4+4).reduce((s,v,j)=>sum(s,directions[i*4+j],v),zero)}))
 return {contacts}
}

export function inverse(f,p,prev,next,dt,axial=false){
 const support=f.simulation.support
 if(!support?.contacts||!f.joints.neck_01)return {error:'缺少全身支撑数据'}
 const parts=segments(f,p)
 const needs=inertialLoads(segments(prev,p),parts,segments(next,p),dt)
 const loads=Object.fromEntries(needs.map(c=>[c.id,opposite(c)]))
 const bar=f.equipment.bar
 const plate={id:'plates',point:[bar.position[0],0,bar.position[2]],forceN:[0,f.contact?.plateN??0,0]}
 // At liftoff, recompute the minimum preload for the dynamic COM.
 // A prescribed plate share based on a different segment model can put
 // the foot resultant behind the heel. Never increase the plate load.
 if(plate.forceN[1]>0){
  const heel=-.065*Math.cos(f.toe)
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
 const pad=axial&&f.motionId==='bench'?{id:'head',point:[head.point[0],-.001,head.point[2]],
  forceN:[0,Math.max(0,head.forceN[1]),0]}:null
 const feet=supportSolve(f,support,pad?equilibrium([...needs,opposite(plate),opposite(pad)]):aggregate)
 if(pad)feet.contacts?.push(pad)
 const result={engine:'Newton–Euler WASM',dt,needs,aggregate,plate,grip,contacts:feet.contacts}
 if(feet.error)return {...result,error:feet.error}
 const residual=equilibrium([...Object.values(loads),plate,...feet.contacts])
 result.residual=residual
 if(!residual.balanced||!grip.residual.balanced)return {...result,error:'三维平衡残差超限'}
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
 if(!closure.balanced)return {...result,error:'人体分段受力未闭合'}
 return {...result,rows,closure}
}
