// Fixed pose, wrench and contact distribution. Each shared path has one
// variable across all rows. One independent bounded slack per equation
// implements |R F - target| <= tol without relaxing muscle capacity.
export function explainCapacity(motor,recruit,isTrunk,tol=.1,subsets={}){
 const {ledger,bounds,state,actuators:{caps,passive,range}}=motor
 const outside=bounds.filter(v=>v.gap>tol).map(v=>v.axis)
 const index=new Map(state.ids.map((id,i)=>[id,i]))
 function fits(rows,dynamic=false){
  if(!rows.length)return true
  if(!dynamic&&rows.some(r=>outside.includes(r.axis)))return false
  const indices=new Map()
  for(const row of rows)for(const {id} of row.terms)if(!indices.has(id))indices.set(id,indices.size)
  const n=indices.size+rows.length
  const E=[],b=[]
  for(const [i,row] of rows.entries()){
   const a=Array(n).fill(0)
   let rhs=row.target
   for(const {id,arm} of row.terms){
    const j=index.get(id)
    rhs-=arm*(dynamic?range.min[j]:passive[j])
    a[indices.get(id)]+=arm*(dynamic?range.span[j]:caps[j])/100
   }
   a[indices.size+i]=2*tol/100
   E.push(a);b.push((rhs+tol)/100)
  }
  // Retry inconclusive solves in unscaled SI units. No change to
  // feasible forces or physical tolerance. Verify the primal witness.
  for(const scale of [1,100]){
   const r=recruit({E:E.map(row=>row.map(x=>x*scale)),b:b.map(x=>x*scale),
    capacity:Array(n).fill(1),weights:Array(n).fill(0),R:[],bias:[]})
   if(r.status==='infeasible')return false
   if(r.y&&E.every((a,i)=>Math.abs(a.reduce((s,v,j)=>s+v*r.y[j],0)-b[i])<1e-7))return true
  }
  return null
 }
 const spine=fits(ledger.filter(x=>isTrunk(x.axis)))
 const limb=fits(ledger.filter(x=>!isTrunk(x.axis)))
 const all=spine&&limb?fits(ledger):false
 const cause=[spine,limb,all].includes(null)?'unknown':!spine&&!limb?'both':!spine?'spine':!limb?'limb':!all?'cross':'dynamic'
 const regions={}
 if(spine===false)for(const [key,includes] of Object.entries(subsets)){
  regions[key]=fits(ledger.filter(x=>includes(x.axis)))
 }
 return {cause,outside,...(Object.keys(regions).length?{regions}:{}),dynamicPossible:all&&range?fits(ledger,true):null}
}
