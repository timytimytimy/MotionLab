// Causal muscle sharing. Variables are increments above the activation
// reachable by switching excitation off. Never clip an infeasible torque
// into a seemingly balanced pose. Recovery and fatigue are scenario rates.
import {recruit} from './wasm/recruit.js'
export const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0)
export const add=(a,b,k=1)=>a.map((x,i)=>x+k*b[i])
export const sub=(a,b)=>add(a,b,-1)
export const mul=(a,k)=>a.map(x=>x*k)
export const norm=a=>Math.hypot(...a)
export const unit=a=>mul(a,1/Math.max(1e-10,norm(a)))
export const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a]

// Regional endurance coefficients (Frey Law et al.). Isometric priors,
// not a calibration of a heavy concentric or eccentric repetition.
const rates={ankle:[.00589,.00058],knee:[.015,.00149],trunk:[.00755,.00075],
 shoulder:[.0182,.00168],elbow:[.00912,.00094],hand:[.0098,.00064],other:[.0097,.00091]}

export function motor({arms,caps,target,passive,floor,cost,region},prev,dt,options={}){
 const m=caps.length,n=target.length
 const fatigue=caps.map((_,i)=>prev?.fatigue[i]??0)
 const available=caps.map((c,i)=>c*(1-fatigue[i]))
 const previous=prev?.a??caps.map(()=>0)
 const lower=previous.map((p,i)=>Math.min(1,Math.max(prev?p*Math.exp(-dt/.06):0,(floor?.[i]??0)/Math.max(1e-8,available[i]))))
 const upper=previous.map((p,i)=>prev?1-(1-p)*Math.exp(-dt/.025):1)
 const base=lower.map((x,i)=>Math.min(x,upper[i]))
 const range=upper.map((x,i)=>x-base[i])
 const fixed=base.map((v,i)=>v*available[i]+(passive?.[i]??0))
 const capacity=range.map((v,i)=>v*available[i])
 const E=target.map((_,j)=>capacity.map((v,i)=>arms[i][j]*v/100))
 const bias=target.map((x,j)=>x-dot(arms.map(r=>r[j]),fixed))
 const b=mul(bias,.01)
 const h=prev? .4:0
 const penalty=caps.map((c,i)=>cost?(c/cost[i])**2:1)
 const weights=range.map((v,i)=>penalty[i]*v*v*(1+h))
 const gradient=range.map((v,i)=>2*v*penalty[i]*(base[i]+h*(base[i]-previous[i])))
 function solve(reserve){
  // Free signed auxiliary variables in Nm, not counted as muscle work.
  const mat=reserve?E.map((row,j)=>row.concat(b.map((_,k)=>+(j===k)*.01))):E
  const w=reserve?weights.concat(b.map(()=>2)):weights
  const g=reserve?gradient.concat(b.map(()=>0)):gradient
  return recruit({E:mat,b,capacity,weights:w,gradient:g,R:[],bias:[]})
 }
 let result=solve(false)
 const reserve=!result.y
 if(reserve)result=solve(true)
 if(!result.y)throw Error('动态募集无解 '+result.status)
 const forces=add(fixed,result.y)
 options.audit?.({E,b,weights,gradient,capacity,forces,fixed,reserve})
 const error=target.map((x,j)=>x-dot(arms.map(r=>r[j]),forces))
 const a=base.map((v,i)=>v+result.y[i]/Math.max(1e-10,available[i]))
 const next=fatigue.map((f,i)=>{
  if(options.fatigue===false)return 0
  const [F,R]=rates[Array.isArray(region)?region[i]:region??'other']
  return Math.max(0,Math.min(1,f+dt*(F*a[i]*(1-f)-R*f)))
 })
 if(![...forces,...a,...error].every(Number.isFinite))throw Error('动态募集数值错误')
 return {forces,a,error,unmet:Math.max(...error.map(Math.abs)),fatigue,state:{a,fatigue:next}}
}
