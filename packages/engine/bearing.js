import {contactCones} from './contact-cone.js'

// A distributed normal reaction may shift within its compressive core.
// Eliminate the unknown centre of pressure: |M| <= core * N. N uses
// the same forces as the torque equations. No independent force source.
export function bearingSolve(recruit,{E,b,capacity,fixed,weights,gradient,contacts=[],bearings,transfer}){
 const result=attempt(recruit,{E,b,capacity,fixed,weights,gradient,contacts,bearings,transfer})
 if(!result?.y||!result.y.every(Number.isFinite))return
 // Recheck the physical forces after the optimizer clips numerical
 // activation overshoot. Never grant support outside the compression core.
 for(const [j,r] of bearings.entries()){
  const normal=r.rows.reduce((s,i,k)=>s+r.normal[k]*(fixed[i]+result.y[i]),r.bias)+(result.normalShift?.[j]??0)
  const moment=r.preload+result.offsets[r.axis]
  if(!(Math.abs(moment)<=normal*r.core+1e-5))return
 }
 return result
}
function attempt(recruit,{E,b,capacity,fixed,weights,gradient,contacts,bearings,transfer}){
 const n=capacity.length
 const columns=bearings.map(r=>r.axis)
 const pad=row=>row.concat(columns.map(()=>0))
 const rows=E.map((row,j)=>row.concat(columns.map(axis=>+(j===axis)/100)))
 const support=contacts.flatMap(c=>contactCones({...c,reserveN:0},capacity,fixed,[],columns.length))
 for(const [k,r] of bearings.entries()){
  const a=Array(n).fill(0)
  let N=r.bias
  for(const [j,i] of r.rows.entries()){
   N+=fixed[i]*r.normal[j]
   a[i]=capacity[i]*r.normal[j]*r.core
  }
  support.push({bound:N*r.core,linear:pad(a),bias:[r.preload],
   A:[Array(n).fill(0).concat(columns.map((_,j)=>+(k===j)))]})
 }
 const problem={E:rows,b,capacity,fixed,R:[],bias:[],cones:support}
 // Minimise the additional bearing moments first. Keep muscle effort
 // and this mechanical constraint in distinct physical units.
 const first=recruit({...problem,weights:Array(n).fill(0).concat(columns.map(()=>1))})
 if(!first.y){
  const freedom=transfer?.()
  if(freedom)return redistribute(recruit,{E,b,capacity,fixed,weights,gradient,contacts,bearings},problem,freedom)
  return
 }
 const shifts=first.x.slice(n)
 const prior=b.slice()
 columns.forEach((j,k)=>prior[j]-=shifts[k]/100)
 const cones=support.map(c=>({...c,linear:c.linear.slice(0,n),A:c.A.map(row=>row.slice(0,n)),
  bias:c.bias.map((v,i)=>v+shifts.reduce((s,t,j)=>s+t*c.A[i][n+j],0))}))
 const best=recruit({E,b:prior,capacity,fixed,weights,gradient,R:[],bias:[],cones})
 const out=best.y?best:first
 const offsets=b.map(()=>0)
 columns.forEach((j,k)=>offsets[j]=shifts[k])
 return {...out,offsets}
}

// Additional force components lie in the null space of the external
// wrench. Minimise complementary energy first, then hold the physical
// transfer fixed while minimising bearing offsets and muscle effort.
function redistribute(recruit,input,problem,{cost,balance,transfers,local}){
 const {bearings,b}=input
 const n=problem.E[0].length
 const free=cost.map(()=>0)
 const rows=problem.E.map(row=>row.concat(free))
 const cones=problem.cones.map(c=>({...c,linear:c.linear.concat(free),A:c.A.map(r=>r.concat(free))}))
 bearings.forEach(({axis,core},i)=>{
  const cone=cones[cones.length-bearings.length+i]
  transfers[i][2].forEach((m,j)=>{
   rows[axis][n+j]=-m/100
   cone.linear[n+j]=transfers[i][3][j]*core
  })
 })
 const E=rows.concat(balance.map(v=>Array(n).fill(0).concat(v)))
 const result=recruit({...problem,E,b:b.concat(balance.map(()=>0)),cones,weights:Array(n).fill(0).concat(cost)})
 if(!result.y)return
 const x=result.x.slice(n)
 const dot=row=>row.reduce((s,v,i)=>s+v*x[i],0)
 const demandShift=b.map(()=>0)
 const transfer=transfers.map(([fy,fz,m],i)=>{
  demandShift[bearings[i].axis]=dot(m)
  return [dot(fy),dot(fz),dot(m),...local(i,x)]
 })
 const normalShift=transfers.map(t=>dot(t[3]))
 const adjusted=bearings.map((r,i)=>({...r,bias:r.bias+normalShift[i]}))
 const second=bearingSolve(recruit,{...input,b:b.map((v,i)=>v+demandShift[i]/100),bearings:adjusted})
 if(second)return {...second,transfer,demandShift,normalShift}
 // The minimum-energy distribution can lie exactly on several bounds.
 // Keep the jointly feasible primal point if the fixed re-solve fails.
 const offsets=b.map(()=>0)
 bearings.forEach(({axis},j)=>offsets[axis]=result.x[input.capacity.length+j])
 return {...result,offsets,transfer,demandShift,normalShift}
}
