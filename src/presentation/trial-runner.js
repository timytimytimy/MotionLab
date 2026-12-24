import {workerMotion} from '../simulation/contract.js'
import {createTrialSession} from '../simulation/trial.js'

// Keep exactly one worker per mounted viewer. Cancel an active solve by
// dropping that worker, but keep a completed trajectory available on exit.
export function trialRunner(lifetime){
 const local=createTrialSession()
 let worker
 function clear(){
  worker?.terminate()
  worker=undefined
  local.clear()
 }
 lifetime?.addEventListener('abort',clear,{once:true})
 async function collect(motion,trial,signal,progress,options){
  if(signal.aborted||lifetime?.aborted)return null
  const rows=[]
  const url=globalThis.motionLabSolvers?.trial
  if(url&&typeof Worker!=='undefined'){
   try{
    worker??=new Worker(url)
    const result=await new Promise((resolve,reject)=>{
     function stop(){clear();resolve(null)}
     function finish(value,error){
      signal.removeEventListener('abort',stop)
      worker.onmessage=worker.onerror=null
      if(error)reject(error)
      else resolve(value)
     }
     signal.addEventListener('abort',stop,{once:true})
     worker.onmessage=({data})=>{
      if(data.error){finish(null,Error(data.error));return}
      rows.push(...data.batch)
      progress(rows.length)
      if(data.done)finish(rows)
     }
     worker.onerror=()=>{finish(undefined);clear()}
     worker.postMessage({...workerMotion(motion),trial,options})
    })
    if(result!==undefined)return result
   }catch(e){
    clear()
    if(e.name!=='SecurityError')throw e
   }
   rows.length=0
  }
  let start=performance.now()
  for(const f of local.analyze(motion,trial,options)){
   rows.push(f)
   if(performance.now()-start>60){
    progress(rows.length)
    await new Promise(r=>setTimeout(r,1))
    if(signal.aborted||lifetime?.aborted)return null
    start=performance.now()
   }
  }
  return rows
 }
 return {collect,clear}
}
