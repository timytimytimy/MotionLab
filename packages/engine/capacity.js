// Axis envelopes with all other axes released. These are outer bounds,
// not simultaneously attainable torques. No inferred gain feeds the solver.
export function capacityReport(block,solved){
 return block.axes.map((axis,j)=>{
  let min=0,max=0
  for(let i=0;i<block.ids.length;i++){
   const arm=block.arms[i][j],p=block.passive?.[i]??0
   const lo=p+(block.floor?.[i]??0),hi=p+block.caps[i]
   min+=arm*(arm<0?hi:lo)
   max+=arm*(arm<0?lo:hi)
  }
  const target=block.target[j]+(solved.transfer?.[j]?.[2]??0)-(solved.offsets?.[j]??0),gap=Math.max(0,min-target,target-max)
  return {axis,target,min,max,gap,error:solved.error[j]}
 })
}
