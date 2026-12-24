import {analyzeTrial} from './trial.js'

// Only send the fields needed by the viewer. Keep solver history local.
self.onmessage=({data:{motionId,trial}})=>{
 try{
  let batch=[]
  for(const frame of analyzeTrial({id:motionId},trial)){
   const {motor,inverse}=frame.simulation
   frame.simulation={inverse:{redistributed:inverse.redistributed,rows:inverse.rows,paired:inverse.paired,plate:inverse.plate,contacts:inverse.contacts,grip:inverse.grip,closure:inverse.closure,error:inverse.error}}
   if(motor){
    const {l,r,spine,ledger,unmet,forces,floorGap}=motor
    frame.simulation.motor={l,r,spine,ledger,unmet,forces,floorGap}
   }
   batch.push(frame)
   if(batch.length===4){self.postMessage({batch});batch=[]}
  }
  self.postMessage({batch,done:true})
 }catch(e){self.postMessage({error:e.message})}
}
