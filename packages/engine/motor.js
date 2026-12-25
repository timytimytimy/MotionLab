import {bearingSolve,projectedBearingSolve} from './bearing.js'
import {contactCones} from './contact-cone.js'
// Causal muscle sharing. Variables are increments above the activation
// reachable by switching excitation off. Never clip an infeasible torque
// into a seemingly balanced pose. Recovery and fatigue are scenario rates.
export const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0)
export const add=(a,b,k=1)=>a.map((x,i)=>x+k*b[i])
export const sub=(a,b)=>add(a,b,-1)
export const mul=(a,k)=>a.map(x=>x*k)
export const norm=a=>Math.hypot(...a)
export const unit=a=>mul(a,1/Math.max(1e-10,norm(a)))
export const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a]

// Reachable interval at constant extreme excitation, normalized to [0,1].
// The rising branch integrates dt/da=(.5+1.5a)*tau/(1-a).
export function activationBounds(p,dt){
 const decay=Math.exp(-.5*dt/.04)
 const lower=p*decay/(1+3*p*(1-decay))
 if(p>=1)return [lower,1]
 let a=p,b=1
 for(let j=0;j<35;j++){
  const m=(a+b)/2
  if(2*Math.log((1-p)/(1-m))-1.5*(m-p)<dt/.01)a=m
  else b=m
 }
 return [lower,(a+b)/2]
}

export function recruitDynamic({recruit,rates},{arms,caps,target,passive,floor,cost,region,tissues,minDrive,maxDrive,contacts,bearings,transfer},prev,dt,options={}){
 if(!Number.isFinite(dt)||dt<=0)throw RangeError("dt")
 const fatigue=caps.map((_,i)=>prev?.fatigue[i]??options.initialFatigue?.[i]??0)
 const available=caps.map((c,i)=>c*(1-fatigue[i]))
 const previous=prev?.a??caps.map(()=>0)
 const bounds=prev&&options.activationDynamics?previous.map(p=>activationBounds(p,dt)):null
 const lower=previous.map((p,i)=>Math.min(1,Math.max(minDrive?.[i]??0,bounds?bounds[i][0]:prev?p*Math.exp(-dt/.06):0,(floor?.[i]??0)/Math.max(1e-8,available[i]))))
 const upper=previous.map((p,i)=>bounds?bounds[i][1]:prev?1-(1-p)*Math.exp(-dt/.025):1)
 // A voluntary limit cannot instantly remove residual activation.
 if(maxDrive)upper.forEach((a,i)=>{
  upper[i]=Math.min(a,Math.max(bounds?bounds[i][0]:0,maxDrive[i]))
 })
 const base=lower.map((x,i)=>Math.min(x,upper[i]))
 const range=upper.map((x,i)=>x-base[i])
 const fixed=base.map((v,i)=>v*available[i]+(passive?.[i]??0))
 const capacity=range.map((v,i)=>v*available[i])
 // In compliant paths the activation bound is nonlinear in tendon force.
 // Transform both endpoints to force before convex recruitment. The objective
 // uses the fraction of available force; recover true activation afterwards.
 const baseline=base.slice(),span=range.slice()
 tissues?.forEach((u,i)=>{
  if(!u)return
  const avail=1-fatigue[i]
  const last=prev?.lengths?.[i]
  const low=u.force(base[i]*avail,last,dt),high=u.force(upper[i]*avail,last,dt)
  fixed[i]=low
  capacity[i]=Math.max(0,high-low)
  const total=u.full-u.idle
  baseline[i]=total>1e-8?(low-u.idle)/total:0
  span[i]=total>1e-8?capacity[i]/total:0
 })
 const E=target.map((_,j)=>capacity.map((v,i)=>arms[i][j]*v/100))
 const bias=target.map((x,j)=>x-dot(arms.map(r=>r[j]),fixed))
 const b=mul(bias,.01)
 const h=prev? .4:0
 const penalty=caps.map((c,i)=>cost?(c/cost[i])**2:1)
 const weights=span.map((v,i)=>penalty[i]*v*v*(1+h))
 const gradient=span.map((v,i)=>2*v*penalty[i]*(baseline[i]+h*(baseline[i]-previous[i])))
 function solve(reserve,support=false){
  // Free signed auxiliary variables in Nm, not counted as muscle work.
  // Protect prescribed virtual work separately from torque slack. If
  // outside its force box, keep a visible shortfall, never invent a force.
  const locked=j=>support&&contacts.some(c=>j>=c.start&&j<c.start+c.count)
  const protect=j=>options.project&&options.protectedRows?.[j]
  const mat=reserve?E.map((row,j)=>row.concat(b.map((_,k)=>+(j===k&&!protect(j)&&!locked(j))*.01))):E
  const rhs=reserve?b.map((v,j)=>protect(j)?
   Math.max(E[j].reduce((s,x)=>s+Math.min(0,x),0),
   Math.min(v,E[j].reduce((s,x)=>s+Math.max(0,x),0))):v):b
  const w=reserve?(options.project?weights.map(()=>0):weights).concat(b.map(()=>options.project?1:2)):weights
  const g=reserve?(options.project?gradient.map(()=>0):gradient).concat(b.map(()=>0)):gradient
  const cones=support?contacts.flatMap(c=>contactCones({...c,reserveN:0},capacity,fixed,[],b.length)):[]
  return recruit({E:mat,b:rhs,capacity,fixed,weights:w,gradient:g,R:[],bias:[],cones})
 }
 let result
 if(bearings?.length){
  result=bearingSolve(recruit,{E,b,capacity,fixed,weights,gradient,contacts,bearings,transfer})
 }
 result??=solve(false)
 const reserve=!result.y
 if(reserve&&options.project&&bearings?.length){
  result=projectedBearingSolve(recruit,{E,b,capacity,fixed,weights,gradient,contacts,bearings,transfer},options.protectedRows)??result
 }
 if(!result.y){
  // First project the requested moment onto the attainable set.
  // Then optimize sharing at that moment. Augmented contact solvers
  // have extra decision variables and keep their own regularization.
  // A shared muscle may serve several joints. Preserve the supported
  // upper-limb wrench before projecting an unattainable trunk demand.
  const coupled=options.project&&contacts?.length?solve(true,true):null
  result=coupled?.y?coupled:solve(true)
  if(result.y&&options.project){
   const feasible=E.map(row=>dot(row,result.x.slice(0,capacity.length)))
   const cones=coupled?.y?contacts.flatMap(c=>contactCones({...c,reserveN:0},capacity,fixed)):[]
   const chosen=recruit({E,b:feasible,capacity,weights,gradient,R:[],bias:[],cones})
   if(chosen.y)result=chosen
  }
 }
 if(!result.y)throw Error('动态募集无解 '+result.status)
 // Retain every projected torque and pressure equation. If the selected
 // reaction misses the support patch, reallocate tensions jointly. When
 // no contact-consistent allocation exists, expose the original residual.
 if(contacts?.length&&!result.offsets){
  const cones=contacts.flatMap(c=>contactCones({...c,reserveN:0},capacity,fixed))
  const x=result.x.slice(0,capacity.length)
  const misses=({bound,linear,bias,A})=>Math.hypot(...A.map((v,i)=>bias[i]+dot(v,x)))>bound+dot(linear,x)+1e-8
  if(cones.some(misses)){
   const fixedMoment={E,b:reserve?E.map(r=>dot(r,x)):b,capacity,weights,gradient,R:[],bias:[]}
   let supported=recruit({...fixedMoment,cones})
   if(!supported.y&&contacts.some(c=>c.reserveN))
    supported=recruit({...fixedMoment,cones:contacts.flatMap(c=>contactCones(c,capacity,fixed))})
   if(supported.y)result=supported
   else if(reserve&&options.project){
    // Shared columns (e.g. latissimus) couple the support reaction to
    // other joints. Reproject the full system with exact contact torques,
    // preserving virtual work. Never accept a newly deficient axis.
    const candidate=solve(true,true)
    if(candidate.y){
     const rhs=E.map(row=>dot(row,candidate.x.slice(0,capacity.length)))
     const tolerance=(options.supportToleranceNm??0)/100
     const stable=rhs.every((v,i)=>{
      const prior=Math.abs(fixedMoment.b[i]-b[i])
      const limit=prior<=tolerance?tolerance:prior+tolerance
      return Math.abs(v-b[i])<=limit+1e-8
     })
     if(stable){
      const optimal=recruit({...fixedMoment,b:rhs,cones})
      result=optimal.y?optimal:candidate
     }
    }
   }
  }
 }
 const forces=add(fixed,result.y)
 options.audit?.({E,b,weights,gradient,capacity,forces,fixed,reserve})
 const error=target.map((x,j)=>x+(result.demandShift?.[j]??0)-(result.offsets?.[j]??0)-dot(arms.map(r=>r[j]),forces))
 const a=base.map((v,i)=>v+result.y[i]/Math.max(1e-10,available[i]))
 const tissue=tissues?.map((u,i)=>u?.read(forces[i],1-fatigue[i],prev?.lengths?.[i],dt))
 tissue?.forEach((v,i)=>{if(v)a[i]=v.activation})
 const next=fatigue.map((f,i)=>{
  if(options.fatigue===false)return 0
  const [F,R]=rates[Array.isArray(region)?region[i]:region??'other']
  if(options.exactRates){
   const k=F*a[i]+R
   return k?f+(F*a[i]/k-f)*(-Math.expm1(-(options.exposureDt??dt)*k)):f
  }
  return Math.max(0,Math.min(1,f+dt*(F*a[i]*(1-f)-R*f)))
 })
 if(![...forces,...a,...error].every(Number.isFinite))throw Error('动态募集数值错误')
 return {transfer:result.transfer,offsets:result.offsets,range:{min:fixed,span:capacity},forces,tissue,a,error,unmet:Math.max(...error.map(Math.abs)),fatigue,state:{a,fatigue:next,...(tissue?{lengths:tissue.map(x=>x?.normalized)}:{})}}
}
