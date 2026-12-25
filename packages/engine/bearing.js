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
 // Express each eccentric moment as an equivalent force at the
 // compression core edge, in kN. Keep muscle effort and previous
 // activation in the same solve, including when a constraint binds.
 const objective=weights.concat(bearings.map(r=>1/(1000*r.core)**2))
 const qp={...problem,weights:objective,gradient:gradient.concat(columns.map(()=>0))}
 const freedom=transfer?.()
 if(freedom){
  const joint=redistribute(recruit,{b,capacity,bearings},qp,freedom)
  if(joint)return joint
 }
 const first=recruit(qp)
 if(!first.y)return
 // A feasible zero-transfer solution is also feasible in the larger
 // problem. Retry that problem in kN before dropping any load paths.
 if(freedom){
  const joint=redistribute(recruit,{b,capacity,bearings},qp,freedom,1000)
  if(joint)return joint
 }
 const offsets=b.map(()=>0)
 columns.forEach((j,k)=>offsets[j]=first.x[n+k])
 return {...first,offsets}
}

// Additional force components lie in the null space of the external
// wrench. Penalize their squared forces in kN with relative compliance,
// preserving the activation objective even at the boundary of the core.
function redistribute(recruit,input,problem,{cost,balance,transfers,local},scale=1){
 const {bearings,b}=input
 const n=problem.E[0].length
 const free=cost.map(()=>0)
 const rows=problem.E.map(row=>row.concat(free))
 const cones=problem.cones.map(c=>({...c,linear:c.linear.concat(free),A:c.A.map(r=>r.concat(free))}))
 bearings.forEach(({axis,core},i)=>{
  const cone=cones[cones.length-bearings.length+i]
  transfers[i][2].forEach((m,j)=>{
   rows[axis][n+j]=-m*scale/100
   cone.linear[n+j]=transfers[i][3][j]*core*scale
  })
 })
 const E=rows.concat(balance.map(v=>Array(n).fill(0).concat(v)))
 const units=cost.reduce((s,c)=>s+1/c,0)/cost.length
 const result=recruit({...problem,E,b:b.concat(balance.map(()=>0)),cones,weights:problem.weights.concat(cost.map(c=>c*units*scale**2/1e6)),gradient:problem.gradient.concat(free)})
 if(!result.y)return
 const x=result.x.slice(n,n+cost.length).map(v=>v*scale)
 const dot=row=>row.reduce((s,v,i)=>s+v*x[i],0)
 const demandShift=b.map(()=>0)
 const transfer=transfers.map(([fy,fz,m],i)=>{
  demandShift[bearings[i].axis]=dot(m)
  return [dot(fy),dot(fz),dot(m),...local(i,x)]
 })
 const normalShift=transfers.map(t=>dot(t[3]))
 const offsets=b.map(()=>0)
 bearings.forEach(({axis},j)=>offsets[axis]=result.x[input.capacity.length+j])
 return {...result,offsets,transfer,demandShift,normalShift}
}

// With infeasible demands, preserve the same contact and disc supports.
// First find the smallest torque residual. Then minimize the ordinary
// physiological objective at the attainable torques, without slack.
export function projectedBearingSolve(recruit,input,protectedRows){
 const {contacts=[],b}=input
 const axes=b.flatMap((_,j)=>protectedRows?.[j]||contacts.some(c=>j>=c.start&&j<c.start+c.count)?[]:[j])
 if(!axes.length)return
 function projected(qp){
  const zero=axes.map(()=>0)
  const pad=row=>row.concat(zero)
  const E=qp.E.map((row,i)=>row.concat(axes.map(j=>i===j ? .01 : 0)))
  const cones=qp.cones.map(c=>({...c,linear:pad(c.linear),A:c.A.map(pad)}))
  const weights=qp.weights.map(()=>0).concat(axes.map(()=>1))
  const best=recruit({...qp,E,cones,weights,gradient:weights.map(()=>0)})
  if(!best.y)return best
  const rhs=qp.b.slice()
  axes.forEach((j,i)=>rhs[j]-=.01*best.x[qp.weights.length+i])
  const result=recruit({...qp,b:rhs})
  return result.y?result:best
 }
 return bearingSolve(projected,input)
}
