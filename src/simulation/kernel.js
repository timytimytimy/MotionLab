import {physics} from '../biomechanics/human/physical.js'
import {inverse as solveInverse} from '../biomechanics/human/inverse.js'
import {loadPath} from '../biomechanics/human/load-path.js'
import {report} from '../biomechanics/human/report.js'
import {compile,createSession} from '../../packages/engine/index.js'
import {taskFor} from '../tasks/lifts.js'
export {resolveLoads,track,change} from '../../packages/engine/index.js'

// V1 adapter. Human geometry, display diagnostics and backend choices stay here.
export function createSimulation(spec){
 const task=spec.task??taskFor(spec.id)
 const inverse=(frame,p,prev,next,dt,opts)=>
  solveInverse(frame,p,prev,next,dt,opts.motor&&opts.axial!==false,task)
 const {body,...adapter}=spec
 const pose=(...args)=>{
  const frame=adapter.pose(...args)
  if(body?.personal)frame.personal=body.personal
  return frame
 }
 const compiled=compile({schema:'motionlab.body/1',id:body?.id??'reference',personal:body?.personal,physics},{
  schema:'motionlab.task/1',id:spec.id??'legacy',...adapter,pose
 },{id:'studio-light-v1',inverse,loadPath,report})
 const {solve,cycle}=createSession(compiled)
 return {
  solve:(p,t,o)=>solve(p,t,{...o,task}),
  cycle:(p,o)=>cycle(p,{...o,task})
 }
}
