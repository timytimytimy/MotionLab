// E1. A compiled model owns immutable definitions. Only a session owns history.
import {createPipeline} from './pipeline.js'
export {resolveLoads,track,change} from './pipeline.js'
export {equilibrium,verticalSupports} from './equilibrium.js'
export {solveSupport} from './support.js'
export {chainState} from './planar-chain.js'
export {recruitDynamic} from './motor.js'
export {recruitStatic} from './static-recruit.js'
export {recruitMuscles,recruitmentStats} from './recruitment.js'
export {plan,parameter} from './compensation.js'
export {step as integrate,rotateCluster,inverseSagittal,floorStep} from './dynamics.js'
export {adaptive} from './adaptive.js'
export {curve} from './pchip.js'

const models=new WeakMap()
let generation=0
function freezeData(v){
 if(v&&typeof v==='object'){
  for(const x of Object.values(v))freezeData(x)
  Object.freeze(v)
 }
 return v
}
const validId=id=>typeof id==='string'&&id.trim().length>0

// BodySpec is SI data. TaskSpec supplies pose and load functions in the
// adapter, or a factory bound to the immutable body. No global registration.
export function compile(body,task,config={id:'builtin/1'}){
 if(body?.schema!=='motionlab.body/1'||!validId(body.id))throw TypeError('BodySpec')
 if(task?.schema!=='motionlab.task/1'||!validId(task.id)||!validId(config.id))throw TypeError('TaskSpec/backend')
 const spec=freezeData(structuredClone(body))
 const bound=task.bindBody?task.bindBody(spec):task
 for(const key of ['pose','loads'])if(typeof bound[key]!=='function')throw TypeError(key)
 const {solve,cycle}=createPipeline(bound,config)
 const identity=JSON.stringify([spec,task.id,bound.duration,config.id,config.version??1,config.capabilities,task.revision,++generation])
 const model=Object.freeze({body:spec,taskId:task.id,duration:bound.duration,backend:config.id})
 models.set(model,{identity,solve,cycle,advance:bound.advance})
 return model
}

function checkState(s){
 if(!Number.isSafeInteger(s?.index)||s.index<0||!Number.isFinite(s.seconds)||s.seconds<0)
  throw RangeError('State')
 function check(x){
  if(typeof x==='number'&&!Number.isFinite(x))throw RangeError('Non-finite history')
  if(x&&typeof x==='object')for(const v of Object.values(x))check(v)
 }
 check(s.history)
 return structuredClone(s)
}

export function createSession(model,initial={index:0,seconds:0,history:null}){
 const compiled=models.get(model)
 if(!compiled)throw TypeError('CompiledModel')
 const {identity,solve,cycle,advance}=compiled
 let state=checkState(initial)
 function live(){if(!state)throw Error('Disposed session')}
 function evaluate(before,{parameters={},progress,options={}},dt){
  if(!Number.isFinite(dt)||dt<=0)throw RangeError('dt')
  const seconds=before.seconds+dt
  const frame=solve(parameters,progress??Math.min(1,seconds/model.duration),options)
  const history=advance?advance(frame,structuredClone(before.history),dt,options):before.history
  const next=checkState({seconds,index:before.index+1,history})
  return {frame,next}
 }
 return Object.freeze({
  solve(...args){live();return solve(...args)},
  *cycle(...args){live();for(const f of cycle(...args)){live();yield f}},
  step(input,dt){
   live()
   const {frame,next}=evaluate(state,input,dt)
   state=next
   return frame
  },
  async *analyze(trial,signal){
   live()
   let cursor=structuredClone(state)
   for await(const sample of trial){
    live()
    signal?.throwIfAborted()
    const {frame,next}=evaluate(cursor,sample,sample.dt)
    cursor=next
    yield frame
   }
  },
  snapshot(){live();return {schema:'motionlab.state/1',identity,state:structuredClone(state)}},
  restore(point){
   live()
   if(point?.schema!=='motionlab.state/1'||point.identity!==identity)throw RangeError('Checkpoint mismatch')
   state=checkState(point.state)
  },
  dispose(){state=null}
 })
}

// A causal trajectory has one history per invocation, including candidate trials.
export function* replay(frames,advance,dt,initial){
 if(!Number.isFinite(dt)||dt<=0)throw RangeError('dt')
 let previous=initial
 for(const frame of frames){
  const result=advance(frame,previous,dt)
  previous=result.state
  yield {frame,result}
 }
}
export {span,pathAt,section,inertialPart} from './paths.js'
export {series,solveSystem,recover} from './system.js'
export {linearize,solveMass,advance} from './response.js'
export {levelCache,solvePlan,solveLevels} from './levels.js'
