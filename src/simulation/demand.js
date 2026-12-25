import {loadAxes} from '../biomechanics/human/load-axes.js'
import {waistDemand} from '../biomechanics/human/motor-column.js'
import {dot} from '../../packages/engine/motor.js'
import {compareDemand,peakDemand} from '../../packages/engine/demand.js'
import {compileTrial} from './contract.js'

// Summaries never keep the 3D meshes, muscle vectors or solver state alive.
export function demandTrace(motion,trial,frames){
 const {level=4,joint=true}=frames[0].provenance?.solve??{}
 const {spec,task,policy,body,reports}=compileTrial(motion,trial,{fit:level>=3})
 const series={},incomplete=frames.length!==trial.frames.length||frames.some(f=>f.error||!f.simulation.inverse?.rows||(level>=3&&!f.simulation.motor))
 const add=(id,m,f)=>(series[id]??=[]).push([m,f])
 let extended=0
 if(!incomplete)for(const f of frames){
  const {inverse:{rows},motor}=f.simulation
  if(f.equipment.bar){
   const cut=motor?.spine?.discs?.[0]??waistDemand(f)
   add('L5',cut.moment,Math.hypot(cut.fy,cut.fz))
   if(['l','r'].some(s=>f.personalQ[s][0]>120))extended++
  }
  for(const s of ['l','r']){
   const side=k=>rows[k+'_'+s]
   if(!side('forearm'))continue
   const projected=side('thigh')?loadAxes(f,s,task.supine):null
   const axis=k=>projected?projected.target[{hip:0,knee:2,ankle:3}[k]]:undefined
   const force=k=>Math.hypot(...side(k).forceN)
   if(side('thigh')){
    add(s+'.hip',axis('hip'),force('thigh'))
    add(s+'.knee',axis('knee'),force('shin'))
    add(s+'.ankle',axis('ankle'),force('foot'))
    add(s+'.shoulder',Math.hypot(...side('upper_arm').momentNm),force('upper_arm'))
    add(s+'.wrist',Math.hypot(...side('hand').momentNm),force('hand'))
   }
   add(s+'.elbow',projected?.elbowNm??dot(side('forearm').momentNm,f.hinge),force('forearm'))
  }
 }
 return {joint,level,series,extended,incomplete,run:frames[0].run,reports,model:spec.model,
  seconds:frames.at(-1).seconds-frames[0].seconds,load:trial.loadKg,
  identity:JSON.stringify([spec.task,body.personal.profile,policy,spec.model]),
  partial:frames.filter(f=>!f.feasible).length}
}
export function compareTraces(a,b,radiusMM){
 if(a?.incomplete||b.incomplete)throw Error('接触、平衡或轨迹不完整，无法比较全程峰值')
 if(a&&a.joint!==b.joint)throw Error('接触求解模式不同，请在相同模式下重设基准')
 if(a&&(a.identity!==b.identity||a.load!==b.load))throw Error('基准的任务、体型、负重或干预不同，请重设基准')
 const radius=radiusMM/1000
 return Object.entries(b.series).map(([id,y])=>({id,...(a?compareDemand(a.series[id],y,radius):{after:peakDemand(y,radius)})}))
}

// A later equilibrium cannot validate fatigue and activation inherited
// from an earlier best-effort solution. Never mutate cached frames.
export function historyQuality(frames){
 let uncertain=false
 return frames.map(f=>{
  if((f.provenance?.solve?.level??4)<3)return 'skipped'
  if(f.error||f.validity==='partial'||f.outputs?.shoulder==='unsupported'){
   uncertain=true
   return f.error?'invalid':'partial'
  }
  return uncertain?'conditional':'continuous'
 })
}
