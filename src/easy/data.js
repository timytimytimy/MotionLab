import {recordTrial} from '../simulation/trial.js'
import {loadKg,parameters} from './scenarios.js'

export const samples=61
// An alternate clock for prescribed examples only. Keep the same samples,
// total time, body, bar and phases. Never rewrite a recorded or Pro trial.
export const elapsed=u=>u+.45*Math.sin(2*Math.PI*u)/(2*Math.PI)
export function phaseAt(time){
 let lo=0,hi=1
 if(time<=0||time>=1)return time
 for(let i=0;i<32;i++){
  const u=(lo+hi)/2
  if(elapsed(u)<time)lo=u
  else hi=u
 }
 return (lo+hi)/2
}
export function trialFor(m,s,progressive=false){
 const trial=recordTrial(m,parameters(m,s),{},loadKg(m.id),samples)
 if(progressive){
  const total=trial.frames.at(-1).seconds
  for(const row of trial.frames)row.seconds=total*elapsed(row.seconds/total)
 }
 return trial
}
export const complete=r=>r?.values?.length===samples&&!needsPace(r)&&r.values.every(v=>v?.[0]===1&&v.length>1&&v.every(Number.isFinite))
export const needsPace=r=>r?.gaps?.some(gap=>gap>0)??false
export function pairFor(current,reference,original=false){
 const requested=needsPace(current)||needsPace(reference)
 const available=requested&&complete(current?.paced)&&complete(reference?.paced)&&
  current.paced.seconds===current.seconds&&reference.paced.seconds===current.seconds
 const paced=available&&!original
 return {current:paced?current.paced:current,reference:paced?reference.paced:reference,available,paced}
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
 if(!groups||values.length!==samples)throw Error('张力数据不完整')
 const gaps=frames.map(f=>Math.max(0,...(f.issues??[]).filter(x=>x.code==='moment-gap').map(x=>x.value)))
 return {groups,values,seconds:frames.at(-1).seconds,...(gaps.some(Boolean)?{gaps}:{})}
}
