import {analyzeTrial} from './trial.js'

// Only send the fields needed by the viewer. Keep solver history local.
self.onmessage=({data:{motionId,task,trial}})=>{
 try{
  let batch=[]
  for(const frame of analyzeTrial({id:motionId,task},trial)){
   const {motor,inverse}=frame.simulation
   frame.simulation={inverse:{patches:inverse.patches,redistributed:inverse.redistributed,rows:inverse.rows,paired:inverse.paired,plate:inverse.plate,contacts:inverse.contacts,grip:inverse.grip,closure:inverse.closure,error:inverse.error}}
   if(motor){
    const {l,r,spine,bounds,series,ledger,unmet,forces,floorGap,diagnosis}=motor
    frame.simulation.motor={l,r,spine,bounds,series,ledger,unmet,forces,floorGap,diagnosis}
   }
   batch.push(frame)
   if(batch.length===4){self.postMessage({batch});batch=[]}
  }
  self.postMessage({batch,done:true})
 }catch(e){self.postMessage({error:e.message})}
}
