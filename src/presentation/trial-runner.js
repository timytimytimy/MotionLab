import {workerMotion} from '../simulation/contract.js'
import {analyzeTrial} from '../simulation/trial.js'

// Keep the existing single-file build and hosts without Workers usable.
export async function collectTrial(motion,trial,signal,progress){
 const rows=[]
 const url=globalThis.motionLabSolvers?.trial
 if(url&&typeof Worker!=='undefined'){
  let worker
  try{
   worker=new Worker(url)
   const result=await new Promise((resolve,reject)=>{
    signal.addEventListener('abort',()=>resolve(null),{once:true})
    worker.onmessage=({data})=>{
     if(data.error){reject(Error(data.error));return}
     rows.push(...data.batch)
     progress(rows.length)
     if(data.done)resolve(rows)
    }
    worker.onerror=()=>resolve(undefined)
    worker.postMessage({...workerMotion(motion),trial})
   })
   if(result!==undefined)return result
  }catch(e){
   if(e.name!=='SecurityError')throw e
  }finally{worker?.terminate()}
  rows.length=0
 }
 let start=performance.now()
 for(const f of analyzeTrial(motion,trial)){
  rows.push(f)
  if(performance.now()-start>60){
   progress(rows.length)
   await new Promise(r=>setTimeout(r,1))
   if(signal.aborted)return null
   start=performance.now()
  }
 }
 return rows
}
