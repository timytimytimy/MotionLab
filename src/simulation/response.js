import {physics} from '../biomechanics/human/physical.js'
import {linearize,advance,solveMass} from '../../packages/engine/response.js'
import {add,dot,mul} from '../../packages/engine/motor.js'
import {taskFor,responseSpec} from '../tasks/lifts.js'
import {segments} from '../biomechanics/human/segments.js'
import {inverse} from '../biomechanics/human/inverse.js'
import {cavity} from '../biomechanics/human/spine.js'

const clamp=(x,a,b)=>Math.max(a,Math.min(x,b))
const limit=(v,m)=>clamp(v,-m,m)
const rad=Math.PI/180
// Local perturbation of a preloaded equilibrium. A static IK call maps
// coordinates to anatomy. Only the initial configuration uses a phase.
export function* respond(model,id,p,o,event,step){
 const task=taskFor(id),bench=task.supine,pull=task.plateSupport
 const dt=o.sampleDt??.02,mode=o.control
 if(!['locked','track','free'].includes(mode))throw RangeError('控制模式')
 const opts={...o,clock:undefined,task,motor:true,inverse:false,muscles:false,effort:p.effort,
  unified:true,column:true,collapse:false,initialTrunk:pull?(o.initial??15)/100:0}
 const solve=params=>model.solve(params,pull ? .04 : .5,opts)
 const init=solve(p),spec=responseSpec(task,p,init),zero=spec.K.map(()=>0)
 const pose=q=>solve(spec.pose(q))
 const first=pose(zero),bar=first.equipment.bar,kg=bar.massKg
 const plant=linearize(q=>segments(pose(q),spec.pose(q)),zero)
 const {M,height,travel}=plant
 const side=o.weakSide??'l',base=o.coupling&&task.pressureCoupling?cavity(o.coupling).pressure:o.pressure??task.pressure??12
 const target=o.goal??.06
 const K=spec.K.map((x,i)=>spec.K.map((_,j)=>+(i===j)*x*(mode==='track'?3:1)
  +height[i]*height[j]*5200+travel[i]*travel[j]*(mode==='free'?5200:1200)))
 const D=K.map((row,i)=>row.map((_,j)=>+(i===j)*1.3*Math.sqrt(K[i][i]*M[i][i])))
 // Invert the small-signal compliance at the endpoint to request a
 // displacement, without giving the individual joints a trajectory.
 const locked=mode==='locked'?[spec.z]:[]
 const active=zero.map((_,i)=>i).filter(i=>!locked.includes(i))
 const axis=active.map(i=>height[i])
 const stiffness=1/dot(axis,solveMass(active.map(i=>active.map(j=>K[i][j])),axis))
 let correction=0
 let state={q:zero,v:zero},current=first,previous=first,history,prior,deficit=0,feedback=0,drive=0
 const log=[]
 for(let i=0;i<=Math.round(2/dt);i++){
  const t=i*dt
  const loss=event&&t>=.26&&t<.56?clamp((o.drop??(bench?30:20))/100,0,1):0
  const pressure=base*(bench?1:1-loss)
  const moment=Math.max(0,prior?.spine.discs[0].moment??0)
  const disturbance=spec.disturbance(loss,kg,side,moment)
  // Feedback uses delayed measured deviation, activated muscles and
  // signed torque shortfall. No signal from a future trial or replay.
  const delayed=log[Math.max(0,i-Math.round(.08/dt))]??state
  const cap=bench?kg*9.81*p.grip/400:moment
  const reserve=(o.power??1)*(1-(prior?.fatigue??0))
  const requested=-delayed.q[spec.z]*spec.K[spec.z]*1.3
  const command=mode==='free'?limit(requested,.25*cap*reserve):0
  feedback+=(command-feedback)*(1-Math.exp(-dt/.08))
  drive+=(1-deficit-drive)*(1-Math.exp(-dt/.12))
  const actual=current.equipment.bar.position[1]-bar.position[1]
  correction+=((dot(height,state.q)-actual)-correction)*(1-Math.exp(-dt/.1))
  const thrust=Math.min(stiffness*(target+limit(correction,.015))*drive,kg*9.81*.65*reserve)
  const force=add(mul(height,thrust),disturbance)
  force[spec.z]+=feedback
  const next=advance(plant,state,{force,K,D,locked},dt)
  let after,reason=''
  try{
   after=pose(next.q)
   if(pull&&after.equipment.bar.position[1]<bar.position[1]-.0001)reason='杠片重新触地'
   if(bench&&Math.abs(next.q[1])>8*rad)reason='杠铃侧倾超出局部模型'
   if(!bench&&Math.abs(next.q[spec.z])>12*rad)reason='躯干偏转超出局部模型'
  }catch(e){if(!(e instanceof RangeError))throw e;reason=e.message}
  if(reason&&prior){
   prior.response.stop=reason
   return
  }
  if(reason)throw RangeError(reason)
  const sim=current.simulation
  sim.seconds=t
  sim.inverse=inverse(current,spec.pose(state.q),previous,after,dt,true,task)
  if(!sim.inverse.closure?.balanced){
   if(!prior)throw Error(sim.inverse.error)
   prior.response.stop=sim.inverse.error??'支撑失衡'
   return
  }
  const b=step(current,{...opts,coupling:null,pressure,weakSide:bench?side:null,weakness:loss},history,dt)
  const hands=sim.inverse.grip.contacts.filter(c=>c.id.startsWith('hand-'))
  if(pull){
   b.gripMargin=(o.gripLimit??physics.gripN)-Math.max(...hands.map(c=>Math.hypot(...c.forceN)))
   if(b.gripMargin<-.1)reason='握力不足'
  }
  const gap=Math.max(...[b.l,b.r].map(x=>bench?x.deficits.arm:x.deficits.leg),...b.spine.discs.slice(0,5).map(x=>Math.abs(x.error)))
  deficit+=(clamp(gap/25,0,1)-deficit)*(1-Math.exp(-dt/.1))
  const [,y,z]=current.equipment.bar.position
  const rise=y-bar.position[1],offset=z-bar.position[2]
  const angle=state.q[spec.z]/rad
  if(deficit>.8)reason='持续力矩不足'
  b.response={mode,t,loss,angle,offset,rise,force,feedback,thrust,disturbance:disturbance[spec.z],q:state.q,
   support:next.support[spec.z],stop:reason,target,deficit}
  if(pull)b.spine.extra=angle
  sim.motor=b;sim.method='local-forward'
  sim.recruitment={...b,status:b.unmet>.1?'partial':'ok'}
  current.replayTime=t/2
  yield current
  if(reason)return
  history=b.state;prior=b;log.push(state);state=next;previous=current;current=after
 }
}
