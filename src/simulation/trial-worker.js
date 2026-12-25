import {createTrialSession} from './trial.js'

const session=createTrialSession({maxFrames:128})
self.onmessage=({data:{motionId,task,trial,options}})=>{
 try{
  let batch=[]
  for(const frame of session.analyze({id:motionId,task},trial,options)){
   const {motor,inverse}=frame.simulation
   frame.simulation={...frame.simulation}
   delete frame.simulation.support
   if(inverse){
    const {patches,redistributed,rows,paired,plate,contacts,grip,closure,error}=inverse
    frame.simulation.inverse={patches,redistributed,rows,paired,plate,contacts,grip,closure,error}
   }
   if(inverse&&frame.provenance.solve.level<4)frame.simulation.inverse.needs=inverse.needs
   if(motor){
    const {l,r,spine,bounds,series,ledger,unmet,forces,floorGap,driveGap,diagnosis}=motor
    frame.simulation.motor={l,r,spine,bounds,series,ledger,unmet,forces,floorGap,driveGap,diagnosis}
   }
   batch.push(frame)
   if(batch.length===4){self.postMessage({batch});batch=[]}
  }
  self.postMessage({batch,done:true})
 }catch(e){self.postMessage({error:e.message})}
}
