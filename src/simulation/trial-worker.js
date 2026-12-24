import {analyzeTrial} from './trial.js'

// Only send the fields needed by the viewer. Keep solver history local.
self.onmessage=({data:{motionId,trial}})=>{
 try{
  let batch=[]
  for(const frame of analyzeTrial({id:motionId},trial)){
   const {motor,inverse}=frame.simulation
   frame.simulation={inverse:{rows:inverse.rows,paired:inverse.paired,plate:inverse.plate}}
   if(motor){
    const {l,r,spine,ledger,unmet}=motor
    frame.simulation.motor={l,r,spine,ledger,unmet}
   }
   batch.push(frame)
   if(batch.length===4){self.postMessage({batch});batch=[]}
  }
  self.postMessage({batch,done:true})
 }catch(e){self.postMessage({error:e.message})}
}
