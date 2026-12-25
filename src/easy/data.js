import {recordTrial} from '../simulation/trial.js'
import {loadKg,parameters} from './scenarios.js'

export const samples=61
export function trialFor(m,s){
 return recordTrial(m,parameters(m,s),{},loadKg(m.id),samples)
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
