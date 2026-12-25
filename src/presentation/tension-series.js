// Time is normalized per movement. A trial may start at a nonzero timestamp.
// Snap only roundoff in the fractional index, never the measured force.
// Otherwise an exact frame can inherit a gap from a missing neighbour.
const snap=i=>Math.abs(i-Math.round(i))<1e-9?Math.round(i):i
export function indexAt(row,t){
 const progress=Math.max(0,Math.min(1,t))
 const times=row?.times
 if(!times)return snap(progress*((row?.values?.length??61)-1))
 const at=progress*row.seconds
 let a=0,b=times.length-1
 while(b-a>1){
  const k=(a+b)>>1
  if(times[k]<=at)a=k
  else b=k
 }
 const i=a+(at-times[a])/(times[b]-times[a])
 return snap(i)
}
export function read(row,j,k){
 const lo=Math.floor(k),hi=Math.ceil(k)
 const x=row?.values[lo]?.[1+j],y=row?.values[hi]?.[1+j]
 return x==null||y==null?null:x+(y-x)*(k-lo)
}
const grid=row=>row?.values.map((_,i)=>row.times?row.times[i]/row.seconds:i/(row.values.length-1))??[]
export function pairedSeries(current,ref,j){
 const positions=[...new Set([...grid(current),...grid(ref)])].sort((a,b)=>a-b)
 const sample=row=>positions.map(t=>read(row,j,indexAt(row,t)))
 return {positions,live:sample(current),base:sample(ref)}
}
export function trialSeries(frames){
 let groups
 const values=frames.map(f=>{
  const b=f.simulation.motor
  if(!b||f.error)return null
  const unpack=s=>[...(b[s]?.names??[]),...(b.spine?.names??[])]
  const left=unpack('l'),right=unpack('r')
  groups??=left.map(({label,meshes})=>[label,meshes])
  if(left.length!==groups.length||left.some((x,i)=>x.label!==groups[i][0]||right.length&&right[i]?.label!==x.label))throw Error('肌群映射不一致')
  return [f.feasible&&f.validity!=='partial'?1:0,...[...left,...right].map(x=>Number.isFinite(x.sum)?Math.round(x.sum*10)/10:null)]
 })
 if(!groups)return null
 const times=frames.map(f=>f.seconds-frames[0].seconds)
 return {groups,values,times,seconds:times.at(-1)}
}
