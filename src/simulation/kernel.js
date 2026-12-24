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
 const compiled=compile({schema:'motionlab.body/1',id:'studio-v1'},{
  schema:'motionlab.task/1',id:spec.id??'legacy',...spec
 },{id:'studio-light-v1',inverse,loadPath,report})
 const {solve,cycle}=createSession(compiled)
 return {
  solve:(p,t,o)=>solve(p,t,{...o,task}),
  cycle:(p,o)=>cycle(p,{...o,task})
 }
}
