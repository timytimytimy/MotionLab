// Fixed task and capacity. Each grid point is a new complete static solve.
// An empty sampled set cannot establish global infeasibility.
export async function plan({pose,baseline,restricted,axes,evaluate,signal,progress}){
 const grid=[{pose,penalty:0}]
 for(const {read,set,step,radius,weight,min,max} of axes){
  const origin=read(pose)
  const previous=grid.splice(0)
  for(const item of previous)for(let i=-radius;i<=radius;i++){
   const v=origin+i*step
   if(v<min||v>max)continue
   const p=structuredClone(item.pose)
   set(p,v)
   grid.push({pose:p,penalty:item.penalty+weight*(i/radius)**2})
  }
 }
 const run=async(p,settings,penalty=0)=>{
  signal?.throwIfAborted()
  let r
  try{r=await evaluate(p,settings)}
  catch(e){if(!(e instanceof RangeError))throw e;r={reason:e.message}}
  const score=r.cost+penalty
  return {...r,pose:p,settings,score:r.reason||!Number.isFinite(score)?Infinity:score}
 }
 const before=await run(pose,baseline),locked=await run(pose,restricted)
 const candidates=[],rejected={}
 let last=performance.now()
 for(const [i,item] of grid.entries()){
  const result=item.penalty===0?locked:await run(item.pose,restricted,item.penalty)
  if(Number.isFinite(result.score))candidates.push(result)
  else{
   const reason=result.reason||'缺少求解数据'
   rejected[reason]=(rejected[reason]??0)+1
  }
  if(progress&&performance.now()-last>25){
   progress(i+1,grid.length)
   await new Promise(resolve=>setTimeout(resolve,0))
   last=performance.now()
  }
 }
 signal?.throwIfAborted()
 candidates.sort((a,b)=>a.score-b.score)
 return {before,locked,candidates,rejected,total:grid.length,status:candidates.length?'found':'unknown'}
}
export function parameter(field,radius,weight,step=field.step){
 const {key,min,max}=field
 return {min,max,step,radius,weight,read:p=>p[key],set:(p,v)=>{p[key]=v}}
}
