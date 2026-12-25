import {seriesReport} from '../biomechanics/human/series-report.js'
import {capacityReport} from '../../packages/engine/capacity.js'
import {physics} from '../biomechanics/human/physical.js'
import {respond} from './response.js'
import {taskFor} from '../tasks/lifts.js'
import {replay} from '../../packages/engine/index.js'
import {motor,restBetweenSets} from '../biomechanics/human/motor.js'
import {solveSystem} from '../../packages/engine/system.js'
import {limb,prepareLimb} from '../biomechanics/human/motor-limbs.js'
import {chamberState} from '../biomechanics/human/stack.js'
import {trunk,prepareTrunk} from '../biomechanics/human/motor-column.js'

export function phase(id,t,event){
 const task=taskFor(id)
 return event&&task.clock?task.clock(t):t
}
export function step(frame,options,prev,dt=.04){
 const d=frame.simulation.inverse
 if(!d?.closure?.balanced)throw Error(d?.error??'缺少逆动力学')
 const o={task:taskFor(frame.motionId),...options,power:options.power??1}
 if(o.unified){
  const left=prepareLimb(frame,'l',o),right=prepareLimb(frame,'r',o),back=prepareTrunk(frame,o,[left.blocks,right.blocks])
  const {parts,state,actuators,ledger,extensions,floorGap,forces,driveGap}=solveSystem([...left.blocks,...right.blocks,back.block],motor,prev,dt,{...o,project:!!frame.personal,supportToleranceNm:physics.supportToleranceNm})
  const l=left.finish(...parts.slice(0,3)),r=right.finish(...parts.slice(3,6)),spine=back.finish(parts[6])
  if(frame.personal)state.head={l:l.joints.upper_arm.centre.localMM,r:r.joints.upper_arm.centre.localMM}
  const names=[...l.names,...r.names,...spine.names]
  const bounds=[...left.blocks,...right.blocks,back.block].flatMap((b,i)=>capacityReport(b,parts[i]))
  const report=frame.personal?seriesReport([...left.blocks,...right.blocks,back.block],state,forces,frame.personal.scale):undefined
  const b={l,r,spine,driveGap,bounds,actuators,unmet:Math.max(l.unmet,r.unmet,spine.unmet),ledger,extensions,floorGap:Math.max(floorGap,spine.wall?.shortfallN??0),forces,state,
   activation:Math.max(...state.a),fatigue:Math.max(...names.map(x=>x.fatigue))}
  if(o.deferred)o.deferred.set(b,report)
  else b.series=report?.()
  return b
 }
 const l=limb(frame,'l',o,prev?.l,dt),r=limb(frame,'r',o,prev?.r,dt)
 const spine=trunk(frame,o,prev?.spine,dt)
 const names=[...l.names,...r.names,...spine.names]
 return {l,r,spine,unmet:Math.max(l.unmet,r.unmet,spine.unmet),
  activation:Math.max(...names.map(x=>x.activation)),fatigue:Math.max(...names.map(x=>x.fatigue)),
  state:{l:l.state,r:r.state,spine:spine.state}}
}
export function* sequence(model,id,p,o={},event=true){
 const task=taskFor(id)
 const clock=t=>phase(task,t,event)
 const options={...o,clock,effort:p.effort,motor:true,muscles:false,inverse:true,task,...task.trial?.(o,event)}
 if(o.unified&&task.plateSupport){
  options.initialTrunk=(o.initial??15)/100
  options.singleHistory=true
 }
 function* poses(){
  for(let i=0;i<=100;i++)yield model.solve(p,i/100,options)
 }
 let i=0
 const advance=(f,prev,dt)=>step(f,options,prev,dt)
 for(const {frame,result} of replay(poses(),advance,.04,o.unified&&o.previousSet?restBetweenSets(o.previousSet,o.restSeconds??0):undefined)){
  frame.simulation.motor=result
  if(frame.stack&&o.coreVisible)frame.core={...chamberState({link:{air:result.spine.gas}},{}),show:true}
  if(frame.simulation.inverse.grip){
   const hands=frame.simulation.inverse.grip.contacts.filter(c=>c.id.startsWith('hand-'))
   result.gripMargin=(o.gripLimit??frame.personal?.profile.gripN??physics.gripN)-Math.max(...hands.map(c=>Math.hypot(...c.forceN)))
  }
  frame.simulation.method=o.unified?'shared-recruitment':'dynamic-inverse-recruitment'
  frame.simulation.recruitment={...result,status:result.unmet>.1||result.gripMargin<0?'partial':'ok'}
  frame.replayTime=i++/100
  yield frame
 }
}

// Compare whole repetitions, including the changing activation envelope.
// A candidate never inherits the previous candidate's fatigue history.
export function assess(frames){
 let effort=0,missing=0,worst=0
 for(const frame of frames){
  const {l,r,spine}=frame.simulation.motor
  for(const x of [l,r,spine]){
   const cost=x.names.reduce((s,g)=>s+g.activation**2+g.fatigue**2,0)
   effort+=cost
   missing+=x.unmet**2
   worst=Math.max(worst,x.unmet)
  }
 }
 return {score:(effort+missing)/frames.length,worst}
}
export function variants(motion,p){
 const candidate=(motion.task??taskFor(motion.id)).candidate
 if(!candidate)return []
 const {key,label,step:d,min,max,unit}=candidate
 const field=motion.fields.find(f=>f.key===key)
 return [-d,d].map(v=>p[key]+v).filter(v=>v>=(field?.min??min)&&v<=(field?.max??max))
  .map(v=>({p:{...p,[key]:v},label:label+' '+p[key]+' → '+v+unit}))
}
export async function runCycle(model,motion,p,o,event,search,cancelled,progress){
 const tasks=[{p,label:'当前姿势'},...(search?variants(motion,p):[])]
 let best,base,rejected=0
 for(const [j,item] of tasks.entries()){
  const frames=[]
  let last=performance.now()
  try{
   for(const frame of sequence(model,motion.id,item.p,o,event)){
    frames.push(frame)
    if(performance.now()-last>=22){
     progress((j+frames.length/101)/tasks.length)
     await new Promise(resolve=>setTimeout(resolve,0))
     if(cancelled())return
     last=performance.now()
    }
   }
  }catch(e){
   if(!j)throw e
   if(!(e instanceof RangeError)&&!e.message.includes('接触约束'))throw e
   rejected++
   continue
  }
  const result={...item,frames,...assess(frames)}
  base??=result
  if(!best||result.score<best.score&&result.worst<=base.worst+.01)best=result
 }
 return {...best,baseline:base.score,attempts:tasks.length,rejected}
}

// A comparison uses separate histories even when both runs start at the
// same loaded equilibrium. Failed runs end at their last valid frame.
export async function runResponse(model,motion,p,o,event,compare,cancelled,progress){
 const modes=compare?['locked','track','free']:[o.control]
 const trials={}
 for(const [j,control] of modes.entries()){
  const frames=[]
  let last=performance.now()
  for(const f of respond(model,motion.id,p,{...o,control},event,step)){
   const result=f.simulation.motor
   if(f.stack&&o.coreVisible)f.core={...chamberState({link:{air:result.spine.gas}},{}),show:true}
   frames.push(f)
   if(performance.now()-last>=24){
    progress((j+frames.length/101)/modes.length)
    await new Promise(resolve=>setTimeout(resolve,0))
    if(cancelled())return
    last=performance.now()
   }
  }
  trials[control]=frames
 }
 return {trials,frames:trials[o.control],label:'E5 · 局部正向响应'}
}
