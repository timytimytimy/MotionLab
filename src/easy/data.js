import {recordTrial} from '../simulation/trial.js'
import {loadKg,parameters} from './scenarios.js'

export const samples=61
export function trialFor(m,s,pose=parameters(m,s)){
 return recordTrial(m,pose,{},loadKg(m.id),samples,{},{retime:false,contactHz:120})
}
export function indexAt(row,t){
 if(!row?.times)return t*(samples-1)
 const at=Math.max(0,Math.min(1,t))*row.seconds
 let a=0,b=row.times.length-1
 while(b-a>1){
  const k=(a+b)>>1
  if(row.times[k]<=at)a=k
  else b=k
 }
 return a+(at-row.times[a])/(row.times[b]-row.times[a])
}
export function compress(frames){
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
 if(!groups||values.length<samples)throw Error('张力数据不完整')
 const gaps=frames.map(f=>Math.max(0,...(f.issues??[]).filter(x=>x.code==='moment-gap').map(x=>x.value)))
 const axes=frames.map((f,i)=>gaps[i]?[...new Set(f.simulation.motor.ledger
  .filter(r=>Math.abs(r.error)>.1).map(r=>r.axis))]:[])
 const time=frames.length>samples?{times:frames.map(f=>f.seconds)}:{}
 return {groups,values,seconds:frames.at(-1).seconds,...time,...(gaps.some(Boolean)?{gaps,axes}:{})}
}

// Report each contiguous interval, even when playback skips a short event.
export function gapEvents(row){
 const events=[]
 const region=k=>({hip:'髋',knee:'膝',ankle:'踝',adduction:'髋内收',wrist:'腕',elbow:'肘',shoulder:'肩'}[k.split('.').at(-1)]??(k.includes('/')?'脊柱':'关节'))
 let event
 for(const [i,v] of (row?.gaps??[]).entries()){
  if(!v){event=null;continue}
  const time=row.times?.[i]??row.seconds*i/(row.values.length-1)
  if(!event){event={start:time,peak:0};events.push(event)}
  event.end=time
  if(v>event.peak){
   const axes=row.axes?.[i]??[]
   const name=[...new Set(axes.map(region))].join('、')||'关节'
   Object.assign(event,{at:time,peak:v,name})
  }
 }
 return events
}
