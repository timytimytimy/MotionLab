import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import {prepareTrunk} from '../../src/biomechanics/human/motor-column.js'
import {prepareLimb} from '../../src/biomechanics/human/motor-limbs.js'
import {compileTrial} from '../../src/simulation/contract.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
function audit(f,t,m,b){
 const map=new Map(b.state.ids.map((v,i)=>[v,i]))
 const {policy,task}=compileTrial(m,t)
 const o={...policy,task}
 const limbs=['l','r'].map(s=>prepareLimb(f,s,o).blocks)
 const {block}=prepareTrunk(f,o,limbs)
 const floor=b.state.ids.map(()=>0)
 block.ids.forEach((v,i)=>floor[map.get(v)]=block.floor[i])
 const model=b.ledger.map(v=>[v.axis,v.target,v.error,v.terms.map(x=>[map.get(x.id),x.arm])])
 return {model,floor,...b.actuators}
}
const profiles={base:{},long:{height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03},
 stress:{height:1.68,kg:80,thigh:1.1,shin:.95,torso:.93,upper:.94,lower:.93,hip:1.08,shoulder:1.05}}
import {segments} from '../../src/biomechanics/human/segments.js'
import {hingeParts} from '../../src/biomechanics/human/hinge.js'
for(const id of ['squat','bench','deadlift','sumo-deadlift','elbow-demo']){
 if(process.env.MOTION_IDS&&!process.env.MOTION_IDS.split(',').includes(id))continue
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 for(const [key,p] of Object.entries(profiles))for(const name of Object.keys(m.presets).filter(x=>x!=='custom').slice(0,process.argv[2]?1:Infinity)){
  if(process.env.CASE&&key+','+name!==process.env.CASE)continue
  const t=recordTrial(m,m.makePreset(name),p,id==='elbow-demo'?5:100,61,{capacityMode:process.env.CAPACITY??'size',weighting:process.env.WEIGHTING??'volume'})
  let i=0
  for(const f of analyzeTrial(m,t)){
   const {inverse:d,motor:b}=f.simulation
   const detail=a=>a?.fibers&&[a.patella?.ratio,a.patella?.deltaNm,a.patella?.patellarN,a.fibers.vaslat.forceN,a.fibers.vaslat.f0,
    a.target[2],a.fibers.vaslat.activation,a.fibers.vaslat.strain,a.fibers.vaslat.passiveN,a.patella?.quadricepsN,
    a.patella?.patellofemoralN,Math.max(...Object.values(a.fibers).map(v=>Math.abs(v.errorN))),a.patella?.terms.map(x=>x.arm)]
   const worst=b?.ledger.reduce((x,y)=>Math.abs(x.error)>Math.abs(y.error)?x:y)
   const extra={...validation(b,d,i,f),transfer:b?.spine?.transfer,audit:b?.unmet>.1?audit(f,t,m,b):undefined,diagnosis:b?.diagnosis,wall:b?.spine?.wall,pitch:f.columnPose,discs:b?.spine?.discs.map(r=>[r.moment,r.error,r.pressure,r.passive,r.bearingNm,r.compression,r.discNm,r.coreM,r.muscle,r.stress?.error,r.stress?.front,r.stress?.rear]),bounds:b?.bounds.filter(x=>x.gap>.1),bound:b?.bounds?.find(x=>x.axis===worst?.axis),l:detail(b?.l),r:detail(b?.r),worst:worst?.axis,side:b?.l.deficits,other:b?.r?.deficits}
   const parts=f.equipment.bar?segments(f,{grip:t.gripM*100}):hingeParts(f,t.loadKg)
   const pos=k=>f.joints[k].world
   console.log(JSON.stringify({id,key,name,i:i++,...extra,seconds:f.seconds,timing:t.timing,redistributed:d?.redistributed,scale:f.personal.scale,kg:f.personal.mass.kg,q:f.personalQ?.l,angle:f.angle,
    parts,points:Object.fromEntries(['foot_l','foot_r','toes_l','upper_arm_l','thigh_l','head','spine_05','neck_01','spine_01'].map(k=>[k,pos(k)])),
    gap:f.gripGap,plate:d?.plate?.forceN[1],grips:d?.grip?.contacts,contacts:d?.contacts,net:d?.rows,forces:b?.forces,
    unmet:b?.unmet,limited:b?[...b.l.limited,...b.r?.limited??[]]:[],error:f.error,issues:f.issues,validity:f.validity}))
  }
 }
}

function validation(b,d,i,f){
 if(!b?.spine||!(process.env.V88||process.env.V89))return {}
 const bearing=[b.l,b.r].map(v=>v.joints.upper_arm.socket)
 const out={ribs:b.spine.discs.slice(5).map(r=>r.rib),sockets:bearing.map(v=>v.deficitN)}
 if(!process.env.V89)return out
 const hipLP=i%20===0?{
  axes:b.ledger.filter(v=>['l.hip','l.adduction','l.knee','l.ankle'].includes(v.axis))
   .map(v=>[v.axis,v.target,v.terms.map(t=>[b.state.ids.indexOf(t.id),t.arm])]),
  min:b.actuators.range.min.slice(0,40),span:b.actuators.range.span.slice(0,40)
 }:undefined
 const tracking=process.env.V90?{...(process.env.V91?{
  ...(process.env.V92?{v92:{
   ham:['l','r'].map(s=>f.simulation.tissues[s].hip.posterior),
   centres:b.spine.discs.map(d=>d.stress?.centre??null)
  }}:{}),
  fiberCheck:[b.l,b.r].map(a=>Object.fromEntries(['bflh','semimem','semiten'].map(id=>{
   const u=a.fibers[id]
   return [id,[u.forceN,u.passiveN,u.normalized,u.activation,u.errorN,u.outside]]
  }))),peakDrive:b.activation,patches:d.contacts.filter(c=>c.patches).length
 }:{}),balance:b.ledger.filter(v=>/shoulder[XYZ]/.test(v.axis)).map(v=>[v.target,v.muscle+v.preload,v.error]),
  scap:['l','r'].map(s=>f.joints['scapula_'+s].orientation),axial:d.grip.internal,shoulders:[b.l,b.r].map(v=>{
  const {centre,pectoral,cuffN,reactionN}=v.joints.upper_arm
  return {centre,pectoral,cuffN,reactionN}
 })}:{}
 return {...tracking,hipCurve:b.hipCurve,hipLP,bearing,retry:!!d.shoulderRetry,...out}
}
