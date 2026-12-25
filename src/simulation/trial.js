import {extensionLimit} from '../biomechanics/human/hip-envelope.js'
import {preferContact} from '../../packages/engine/contact-choice.js'
import {physiology,tissueLoads} from '../biomechanics/human/observables.js'
import {explainCapacity} from '../../packages/engine/feasibility.js'
import {recruit} from '../../packages/optimizer-clarabel/recruit.js'
import {patchHistory} from '../../packages/engine/contact-state.js'
import {Quaternion,Vector3} from 'three'
import {schema,compileHuman,compileTrial,controls,manifest} from './contract.js'
import {issue,geometryCheck,wrenchCheck,conclude,stickingCheck} from './legality.js'
import {physics} from '../biomechanics/human/physical.js'
import {barSize} from '../biomechanics/barbell.js'
import {segments} from '../biomechanics/human/segments.js'
import {inverse,connectInverse} from '../biomechanics/human/inverse.js'
import {levelCache,solvePlan,solveLevels} from '../../packages/engine/levels.js'
import {hinge,hingeInverse,hingeParts} from '../biomechanics/human/hinge.js'

import {distribute} from '../biomechanics/human/distribute.js'
import {step} from './motor-cycle.js'
import {coupleContact} from '../biomechanics/human/paired-contact.js'
import {planTempo} from './tempo.js'
import {sampleLoads} from './timeline.js'

// Keep the same pressure balance in every regional counterfactual.
const sections={
 lumbar:k=>k.startsWith('L')||k==='abdominalWall',
 thorax:k=>k.startsWith('T')||k==='abdominalWall',
 caudal:k=>k==='L5/S1'||k==='L4/L5'||k==='abdominalWall'
}
const sides=['l','r'],rad=Math.PI/180
const vector=a=>new Vector3(...a)
const quat=a=>new Quaternion(...a)
const range=(v,min,max,key)=>{
 if(!Number.isFinite(v)||v<min||v>max)throw RangeError(key+' 无效')
 return v
}
function array(v,n,key){
 if(!Array.isArray(v)||v.length!==n||!v.every(x=>Number.isFinite(x)&&Math.abs(x)<100)||
   (n===4&&Math.abs(Math.hypot(...v)-1)>1e-5))throw RangeError('缺少或无效的 '+key)
 return v.slice()
}
// Presets are only a source of examples. No pose generator in the reader.
export function recordTrial(motion,p,profile,loadKg,count=61,intervention={},{retime=true,contactHz=0}={}){
 const body=compileHuman(profile),spec=manifest(motion,body)
 const settings=controls({...intervention,effort:p.effort&&p.offsetM!=null?{...p.effort,left:50}:p.effort??intervention.effort})
 const model=motion.createModel(body)
 const frames=[]
 try{
  if(!Number.isInteger(count)||count<3||count>1800)throw RangeError('帧数无效')
  const sample=t=>{
   const f=model.solve(p,t,{kg:loadKg,massKg:loadKg,motor:true,inverse:false,muscles:false,column:true})
   const row={seconds:t*motion.duration,root:f.joints.root.position,rotations:{},offsets:{}}
   for(const [k,v] of Object.entries(f.joints)){
    row.rotations[k]=v.rotation
    if(k.startsWith('scapula_'))row.offsets[k]=v.position
   }
   const bar=f.equipment.bar
   if(bar){
    const {position,rotation,centerOfMass}=bar
    row.bar={position,rotation,centerOfMass}
    row.plateN=f.contact?.plateN??0
    if(f.columnPose?.flex){
     const {lumbar,thoracic}=f.columnPose.flex
     row.flex={lumbar,thoracic}
    }
   }
   return row
  }
  if(!Number.isFinite(contactHz)||contactHz<0||contactHz>240)throw RangeError('接触采样率无效')
  const transfer=new Set()
  const subdivisions=Math.ceil(contactHz*motion.duration/(count-1))
  for(let i=0;i<count;i++){
   const row=sample(i/(count-1))
   // Subdivide changing plate support in physical time. Keep each original
   // timestamp and position, including both sides of the contact boundary.
   if(i&&((frames.at(-1).plateN??0)>0||(row.plateN??0)>0)){
    transfer.add(frames.at(-1))
    transfer.add(row)
    if(subdivisions>1&&frames.length+subdivisions>1800)throw RangeError('帧数无效')
    for(let k=1;k<subdivisions;k++)frames.push(sample((i-1+k/subdivisions)/(count-1)))
   }
   frames.push(row)
  }
  // The display/contact clock is not a differentiation stencil. At a
  // support transfer it can change by a factor of 16 in one step. Record
  // symmetric IK evaluations on the generator's own clock, including the
  // zero-velocity boundary at the start. These are not recruitment steps.
  if(spec.task.allowed.includes('plates-ground')){
   const h=.001
   for(const [i,row] of frames.entries()){
    if(!transfer.has(row)&&!(row.plateN>0||frames[i-1]?.plateN>0||frames[i+1]?.plateN>0))continue
    const at=offset=>sample(Math.min(1,Math.abs(row.seconds+offset)/motion.duration))
    row.stencil={h,before:at(-h),after:at(h)}
   }
  }
  if(frames.length>1800)throw RangeError('帧数无效')
 }finally{model.local?.dispose()}
 const trial={schema,spec,controls:settings,motionId:motion.id,profile:body.personal.profile,loadKg,gripM:p.grip/100||undefined,toeRad:(p.toe??0)*rad,frames}
 if(retime&&spec.task.scope==='body-bar'&&!spec.task.allowed.includes('thorax-pad')){
  const rows=frames.map(r=>{
   const f={joints:rebuild(body,r),equipment:{},personal:body.personal,simulation:{}}
   return {f,seconds:r.seconds,parts:configure(f,r,trial,{...spec.task,backContact:spec.task.allowed.includes('thorax-shaft')},body)}
  })
  const plan=planTempo(rows)
  if(plan&&plan.factor*motion.duration/(count-1)<=1){
   trial.timing=plan
   for(const r of frames){
    r.seconds*=plan.factor
    if(r.stencil)r.stencil.h*=plan.factor
   }
  }
 }
 return trial
}
function rebuild(body,row){
 const joints={}
 if(Object.keys(row.offsets??{}).some(k=>!/^scapula_[lr]$/.test(k)))throw Error('不允许逐帧改变骨长')
 for(const n of body.nodes){
  const k=n.name,par=joints[n.parent]
  const rotation=array(row.rotations?.[k],4,k)
  let position=n.translation
  if(k==='root')position=array(row.root,3,k)
  if(k.startsWith('scapula_')&&row.offsets?.[k]){
   position=array(row.offsets[k],3,k)
   if(vector(position).distanceTo(vector(n.translation))>.2)throw RangeError('肩胛位移超限')
  }
  const q=par?quat(par.orientation):new Quaternion()
  const world=vector(position).applyQuaternion(q).add(vector(par?.world??[0,0,0])).toArray()
  joints[k]={parent:n.parent||null,rotation,position,world,orientation:q.multiply(quat(rotation)).normalize().toArray()}
 }
 return joints
}
function configure(f,row,trial,task,body,parts=true){
 const {loadKg}=trial
 const at=k=>vector(f.joints[k].world),ori=k=>quat(f.joints[k].orientation)
 if(task.scope==='left-forearm-hand'){
  const axis=vector(body.axes.forearm_l.dof.flexion).normalize()
  const q=quat(f.joints.forearm_l.rotation)
  const v=new Vector3(q.x,q.y,q.z)
  if(v.clone().cross(axis).length()>1e-4)throw RangeError('左肘偏离屈伸轴')
  const angle=2*Math.atan2(v.dot(axis),q.w)
  f.angle=range(Math.atan2(Math.sin(angle),Math.cos(angle))/rad,-.001,130.001,'肘角')
  f.hinge=axis.applyQuaternion(ori('upper_arm_l')).toArray()
  f.palm=vector(body.palms.l).applyQuaternion(ori('hand_l')).toArray()
  return parts?hingeParts(f,loadKg):undefined
 }
 const bar=f.equipment.bar={position:array(row.bar?.position,3,'杠心'),rotation:array(row.bar?.rotation,4,'杠姿'),
  dimensions:barSize,massKg:loadKg}
 if(row.bar.axialN!==undefined){
  if(!Number.isFinite(row.bar.axialN))throw RangeError('沿杠内力无效')
  bar.axialN=row.bar.axialN
 }
 if(row.bar.centerOfMass)bar.centerOfMass=array(row.bar.centerOfMass,3,'杠铃质心')
 const grip=range(trial.gripM,.1,1.31,'握距')
 if(!task.supine)f.toe=range(trial.toeRad??0,-1.4,1.4,'脚尖角')
 f.contact={measured:row.plateMeasured===true,plateN:range(row.plateN??0,0,row.plateMeasured?1e6:loadKg*physics.gravity+.01,'杠片支撑')}
 const contacts=[],onBar=[]
 const weight=loadKg*physics.gravity
 if(task.backContact)onBar.push({id:'back',point:bar.position,forceN:[0,weight,0]})
 const pitch=k=>{
  const a=new Vector3(0,1,0).applyQuaternion(ori(k))
  return Math.atan2(a.z,a.y)
 }
 const pelvis=pitch('pelvis'),chest=pitch('spine_05')
 const flex=row.flex&&{lumbar:range(row.flex.lumbar,0,40,'腰屈'),thoracic:range(row.flex.thoracic,0,30,'胸屈')}
 f.columnPose={pitch:chest-((flex?.lumbar??0)+(flex?.thoracic??0))*rad,pelvis,flex}
 const support=(id,point,prior)=>contacts.push({id,point,forceN:[0,prior,0]})
 f.handPoints={}
 f.personalQ={}
 const total=(f.personal.mass.kg+loadKg)*physics.gravity-f.contact.plateN
 for(const s of sides){
  const sign=s==='l'?1:-1
  const joint=k=>at(k+'_'+s)
  const G=new Vector3(sign*grip/2,0,0).applyQuaternion(quat(bar.rotation)).add(vector(bar.position))
  f.handPoints[s]=G.toArray()
  onBar.push({id:'hand-'+s,point:G.toArray(),forceN:[0,task.backContact?0:(weight-f.contact.plateN)/2,0]})
  const H=joint('thigh'),K=joint('shin'),A=joint('foot'),P=A.clone().lerp(joint('toes'),.5)
  if(task.supine){
   support('back-'+s,[joint('upper_arm').x*.5,physics.padY,joint('upper_arm').z],total*.3)
   support('pelvis-'+s,[H.x,physics.padY,H.z],total*.14)
  }
  support('foot-'+s,[P.x,task.floorY,P.z],total*(task.supine?.06:.5))
  const u=K.clone().sub(H).normalize(),v=A.clone().sub(K).normalize()
  const toe=f.toe??0
  const local=u.clone().applyQuaternion(ori('pelvis').invert())
  f.personalQ[s]=[Math.atan2(local.z,-local.y)/rad,-Math.asin(Math.max(-1,Math.min(1,sign*local.x)))/rad,u.angleTo(v)/rad,
   Math.atan2(-sign*Math.sin(toe)*v.x-Math.cos(toe)*v.z,-v.y)/rad]
 }
 f.gripGap=Math.max(...sides.map(s=>vector(body.palms[s]).applyQuaternion(ori('hand_'+s))
  .add(at('hand_'+s)).distanceTo(vector(f.handPoints[s]))))
 f.stance=100*Math.abs(at('foot_l').x-at('foot_r').x)
 f.simulation.support={contacts,onBar}
 return parts?segments(f,{grip:grip*100}):undefined
}

// L1. The input can be a recorded trajectory without a motion generator.
function poses(motion,trial,context){
 const {body,task,legacy,migrated,run,spec}=context
 const raw=trial.frames
 return raw.map((r,i)=>{
  try{
   const seconds=range(r.seconds,0,1e7,'时间戳')
   if(i)range(seconds-raw[i-1].seconds,.001,1,'帧间隔')
   const t=(seconds-raw[0].seconds)/(raw.at(-1).seconds-raw[0].seconds)
   const f={schema:'motionlab.frame/1',motionId:motion.id,bodyId:body.id,personal:body.personal,
    seconds,t,index:i,run,issues:[],provenance:{model:spec.model,mode:spec.mode,legacy,migrated},replayTime:t,joints:rebuild(body,r),equipment:{},highlights:{},simulation:{}}
   if(legacy)issue(f,'v1-controls-unknown','trial',null,null,'','partial','assumed')
   configure(f,r,trial,task,body,false)
   if(f.equipment.bar){
    f.observations={plateN:r.plateN??null,source:r.plateMeasured?'measured':'prior',
     centerOfMass:r.bar.centerOfMass?.slice()??null}
    geometryCheck(f,task)
   }
   return {seconds,f}
  }catch(e){throw Error('第 '+(i+1)+' 帧 · '+e.message)}
 })
}

const fork=f=>({...f,issues:f.issues.slice(),simulation:{...f.simulation}})
const solveContact=(f,task,grip,dt,needs)=>pair=>inverse(f,{grip,pair},null,null,dt,true,task,needs)

// L2 is deliberately independent of fatigue and recruitment. Never store a
// contact distribution modified by a later muscle solve in this checkpoint.
function netFrame(rows,i,task,grip){
 const f=fork(rows[i].f),seconds=f.seconds
 const dt=i?seconds-rows[i-1].seconds:rows[1].seconds-seconds
 const baseIssueCount=f.issues.length
 const local=rows[i].local
 const needs=local?sampleLoads(local,1):sampleLoads(rows,i)
 if(!f.equipment.bar)f.simulation.inverse=hingeInverse(f,needs)
 else{
  if(i)stickingCheck(f,rows[i-1].f,dt)
  const invalid=f.issues.find(x=>x.impact==='invalid')
  if(invalid){
   f.error='接触无效 · '+invalid.entity+' · '+invalid.code
   f.simulation.inverse={error:f.error,rows:{}}
   delete f.simulation.support
  }else{
   const inv=f.simulation.inverse=solveContact(f,task,grip,dt,needs)()
   if(inv.error){
    issue(f,'balance','system',null,null,'')
    f.error=inv.error
   }
  }
 }
 // dt is the incoming interval for velocity/activation. Fatigue is
 // integrated forward over the NEXT interval; the terminal sample has none.
 const exposureDt=i+1<rows.length?rows[i+1].seconds-seconds:0
 return {f,dt,baseIssueCount,exposureDt}
}

function checkWrenches(f,prev){
 const d=f.simulation.inverse
 const patches=patchHistory([...d.contacts.flatMap(c=>c.patches?.map(r=>({...r,id:c.id}))??[c]),d.plate],prev,physics.friction)
 f.simulation.inverse={...d,patches}
 wrenchCheck(f)
 if(f.issues.some(x=>x.impact==='invalid')){
  f.error='接触反力无效'
  delete f.simulation.motor
  return
 }
 return patches
}

// L3. History belongs to the entire sequence, including any contact retries.
function recruitFrame(f,dt,history,task,policy,grip,joint){
 const {needs}=f.simulation.inverse
 if(f.equipment.bar)f.simulation.headHistory=history?.head
 if(joint&&f.equipment.bar)coupleContact(f,solveContact(f,task,grip,dt,needs),task,history,dt,policy)
 // Avoid switching from point contact to a finite patch only at failure.
 // The inferred loads may move within each patch. External wrenches and
 // supplied measurements stay fixed. Preserve the feasible pair as fallback.
 if(joint&&f.equipment.bar&&!task.supine&&!f.contact.measured){
  const feet=distribute(f,false,history,dt,{task,...policy,transferPlate:task.plateSupport})
  if(feet)f.simulation.inverse=feet
 }
 if(joint&&f.equipment.bar&&f.equipment.bar.axialN===undefined){
  const hands=distribute(f,true,history,dt,{task,...policy,bearings:true})
  if(hands)f.simulation.inverse=hands
 }
 let b=f.simulation.motor=f.equipment.bar?
  step(f,{task,...policy},history,dt):hinge(f,needs,history,dt,policy)
 if(joint&&f.equipment.bar&&b.unmet>physics.supportToleranceNm){
  for(const hands of [true,false]){
   if(![b.l,b.r].some(({deficits:d})=>(hands?Math.max(d.arm,d.wrist):d.leg)>physics.supportToleranceNm))continue
   const saved=f.simulation.inverse
   const next=distribute(f,hands,history,dt,{task,...policy})
   if(!next)continue
   f.simulation.inverse=next
   const test=step(f,{task,...policy},history,dt)
   if(preferContact(b,test,physics.supportToleranceNm))b=f.simulation.motor=test
   else f.simulation.inverse=saved
  }
 }
 // Balanced moments do not guarantee a supported shoulder. Retry the
 // free hand-wrench distribution, then verify every full-body equation.
 if(joint&&f.equipment.bar){
  // Prefer bone contact at alternate valid grips before relying on
  // passive reserve. Fall back to the original support law if necessary.
  const gap=(r,key='geometricGapN')=>Math.max(...[r.l,r.r].map(l=>l.joints.upper_arm.socket[key]))
  if(gap(b)>.01){
   const saved=f.simulation.inverse
   const next=distribute(f,true,history,dt,{task,...policy,bearings:true})
   if(next){
    f.simulation.inverse=next
    const test=step(f,{task,...policy},history,dt)
    if((gap(test)<=.01||gap(b,'deficitN')>.01&&gap(test,'deficitN')<=.01)&&test.unmet<=Math.max(physics.supportToleranceNm,b.unmet+1e-6)&&
      Math.abs(test.spine.wall.error)<=Math.max(.1,Math.abs(b.spine.wall.error)+1e-6)){
     b=f.simulation.motor=test
     next.shoulderRetry=true
    }else f.simulation.inverse=saved
   }
  }
 }
 if(![...b.forces,b.unmet].every(Number.isFinite))throw Error('募集结果异常')
}

function advance(net,previous,task,policy,grip,joint){
 const f=fork(net.f)
 if(previous?.lost)f.issues.splice(net.baseIssueCount,0,
  {code:'history-interrupted',entity:'state',frame:f.index,value:null,bound:null,unit:'',impact:'partial',source:'simulated'})
 if(!f.error&&policy)recruitFrame(f,net.dt,previous?.state,task,{...policy,exposureDt:net.exposureDt},grip,joint)
 const patches=!f.error&&f.equipment.bar?checkWrenches(f,previous?.patches):undefined
 if(f.simulation.motor)f.simulation.physiology=physiology(f.simulation.motor)
 return {f:conclude(f),state:f.simulation.motor?.state,patches,lost:!!(previous?.lost||f.error)}
}

// L4. Read the selected solution only, never a discarded contact candidate.
function project(f,deferred){
 const motor=f.simulation.motor
 if(!motor)return f
 const b={...motor,series:deferred.get(motor)()}
 if(motor.spine)b.spine={...motor.spine,...deferred.get(motor.spine)()}
 if(b.spine)b.hipCurve={l:extensionLimit(b,"l",recruit),r:extensionLimit(b,"r",recruit)}
 if(b.spine&&b.unmet>physics.supportToleranceNm)b.diagnosis=explainCapacity(b,recruit,k=>k.includes('/')||k==='abdominalWall',physics.supportToleranceNm,sections)
 return {...f,simulation:{...f.simulation,motor:b,tissues:tissueLoads(f,b)}}
}

function preview(f,level){
 if(level===1){
  f=fork(f)
  f.simulation={}
  if(f.issues.some(x=>x.impact==='invalid'))f.error='接触几何无效'
  conclude(f)
  f.outputs.net=f.outputs.contact='skipped'
 }
 f.outputs.tension=f.outputs.reaction=f.outputs.history='skipped'
 return f
}

function* execute(motion,trial,options,cache,deferred){
 const plan=solvePlan(options),{level,joint}=plan
 if(![schema,"motionlab.trial/1"].includes(trial?.schema)||trial.motionId!==motion.id)throw Error('轨迹版本或动作不匹配')
 const raw=trial.frames
 if(!Array.isArray(raw)||raw.length<3||raw.length>1800)throw RangeError('需要 3–1800 帧')
 range(trial.loadKg,0,600,'负重')
 if(!trial.profile||typeof trial.profile!=='object'||Array.isArray(trial.profile))throw Error('缺少人体档案')
 if(level>=2&&!connectInverse())throw Error('动态求解器未载入')
 const ctx=compileTrial(motion,trial,{fit:level>=3})
 const {task,run,spec,legacy,migrated}=ctx
 const grip=trial.gripM*100
 const policy={...ctx.policy,deferred}
 const keys=[[motion.id,spec,legacy,migrated,trial.profile,trial.loadKg,trial.gripM,trial.toeRad,raw],
  'base-contact',[ctx.policy,joint],'report']
 yield* solveLevels(cache,plan,keys,raw.length,{
  kinematics:()=>poses(motion,trial,ctx),
  stencil:input=>input.map(({seconds,f},i)=>{
   const parts=f.equipment.bar?segments(f,{grip}):hingeParts(f,trial.loadKg)
   const s=raw[i].stencil
   if(!s||!task.plateSupport)return {seconds,f,parts}
   const h=range(s.h,.001,1,'局部差分间隔')
   const at=(r,dt)=>{
    const pose={joints:rebuild(ctx.body,r),personal:ctx.body.personal,equipment:{},simulation:{}}
    return {seconds:seconds+dt,parts:configure(pose,r,trial,task,ctx.body)}
   }
   return {seconds,f,parts,local:[at(s.before,-h),{seconds,parts},at(s.after,h)]}
  }),
  inverse:(rows,i)=>netFrame(rows,i,task,grip),
  fixed:(net,prev)=>advance(net,prev,task,null,grip,false),
  recruit:(net,prev,coupled)=>advance(net,prev,task,policy,grip,coupled),
  tissue:f=>project(f,deferred),
  output(frame,i,trace){
   if(level<=2)frame=preview(frame,level)
   return {...frame,edge:i===0||i===raw.length-1,run,provenance:{...frame.provenance,solve:trace}}
  }
 })
}

// Old calls remain streaming and uncached. A session owns one bounded replay.
export function createTrialSession({maxFrames=90}={}){
 const cache=levelCache(maxFrames),deferred=new WeakMap()
 return {analyze:(motion,trial,options)=>execute(motion,trial,options,cache,deferred),clear:cache.clear}
}
export function analyzeTrial(motion,trial,options){
 return createTrialSession({maxFrames:0}).analyze(motion,trial,options)
}
