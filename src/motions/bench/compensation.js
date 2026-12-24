import {plan} from '../../../packages/engine/compensation.js'
import {neutral,asym} from './effort.js'
import {ranges} from './solver.js'

// Single-frame jobs use the same local OpenSim worker as normal playback.
// Keep a separate job queue so scrubbing never overwrites a trial.
function localWorker(){
 if(!globalThis.motionLabSolvers?.bench)throw Error('需要本机 OpenSim。')
 return new Worker(globalThis.motionLabSolvers.bench)
}
export async function benchPlan(model,pose,settings,mode,signal,progress,createWorker=localWorker){
 if(settings.massKg!==100||settings.heatLevel!==2||settings.heatShift!==-5)
  throw Error('实验需 100 kg 和默认肩部约束。')
 if(asym(pose.effort)||Object.keys(pose.r).some(k=>pose.l[k]!==pose.r[k])||pose.r.up!==4||pose.r.lift||pose.r.shrug)
  throw Error('请使用双侧对称姿态和均分负荷，肩胛上回旋 4°，不耸肩。')

 const worker=createWorker()
 let id=0
 function wait(job){
  signal.throwIfAborted()
  return new Promise((resolve,reject)=>{
   function finish(fn,v){
    clearTimeout(timer)
    signal.removeEventListener('abort',cancel)
    worker.onmessage=worker.onerror=null
    fn(v)
   }
   const cancel=()=>finish(reject,signal.reason)
   const timer=setTimeout(()=>finish(reject,Error('本机求解超时，请重试。')),30000)
   signal.addEventListener('abort',cancel,{once:true})
   worker.onerror=()=>finish(reject,Error('本机求解器未能加载。'))
   worker.onmessage=({data})=>data.error?finish(reject,Error(data.error)):finish(resolve,data)
   if(job)worker.postMessage(job)
  })
 }
 try{
  if(!(await wait()).ready)throw Error('求解器未就绪。')
  const baseline={...neutral,...pose.effort,capacity:100,side:'both',fixedCapacity:true}
  const restricted={...baseline,muscle:mode,capacity:60}
  const axis=(key,radius,step,weight)=>({
   min:ranges[key][0],max:ranges[key][1],step,radius,weight,
   read:p=>key==='touch'?p.touch:p.r.flare,
   set:(p,v)=>{if(key==='touch')p.touch=v;else p.l.flare=p.r.flare=v}
  })
  return await plan({pose,baseline,restricted,signal,progress,axes:[axis('flare',2,3,.035),axis('touch',2,1,.035)],
   evaluate:async(candidate,effort)=>{
    const p={...candidate,effort}
    const {support}=model.solve(p,.51,{muscles:false}).simulation
    if(!support.residual.balanced||!support.barResidual.balanced)return {reason:'支撑失衡'}
    const {row,stats}=await wait({id:++id,index:122,p:{...p,solverSide:'r',workingStrength:settings.strength}})
    if(!row||!stats)return {reason:'姿态或力量约束未满足'}
    const values=[p.r.flare,p.touch,stats.peak*100,row[17]+row[18]+row[19],row[11],row[30],row[33],row[35]]
    // Penalize elbow assistance in addition to the 33 muscle activations.
    return {values,cost:stats.peak**2+.08*stats.effort+.04*(row[33]/20)**2}
   }})
 }finally{worker.terminate()}
}
