import {curve} from './pchip.js'

// Incremental counterpart to trajectory.py. Only launch one solve at a time
// so a new edit can preempt a background refinement at a sample boundary.
export function adaptive({steps, stride, grid, atol, rtol=.02}) {
  if(!Number.isInteger(steps)||steps<1||stride<2||stride&(stride-1)||steps%stride||
     !atol.length||atol.some(x=>x<0||!Number.isFinite(x)))throw Error('Invalid adaptive grid')
  const rows=new Map()
  const base=Array.from({length:steps/stride+1},(_,i)=>i*stride)
  let spans=base.slice(1).map((b,i)=>[base[i],b]), estimates
  let queue=base.slice(),frames=null,complete=false
  const points=()=>Array.from(rows).sort((a,b)=>a[0]-b[0])
  function add(i,row){
    if(!queue.includes(i)||row!==null&&(row.length!==atol.length||!row.every(Number.isFinite)))throw Error('Invalid knot')
    rows.set(i,row)
    queue.splice(queue.indexOf(i),1)
    if(queue.length)return false
    const sorted=points()
    frames=curve(sorted,grid)
    if(estimates){
      const next=[]
      for(const [j,[a,b]] of spans.entries()){
        const m=(a+b)/2,actual=rows.get(m),estimate=estimates[j]
        if(m-a<=1)continue
        const split=actual&&estimate?
          actual.some((x,k)=>Math.abs(x-estimate[k])>atol[k]+rtol*Math.abs(x)):
          !!(rows.get(a)||actual||rows.get(b))
        if(split)next.push([a,m],[m,b])
      }
      spans=next
    }
    queue=spans.map(([a,b])=>(a+b)/2)
    complete=!queue.length
    if(!complete)estimates=curve(sorted,queue)
    return true
  }
  return {add,get frames(){return frames},get done(){return complete},get count(){return rows.size},
    next(position){
      // Start near the user, then sample both sides before extending the interval.
      return queue.reduce((a,b)=>Math.abs(a-position)<=Math.abs(b-position)?a:b)
    }}
}
