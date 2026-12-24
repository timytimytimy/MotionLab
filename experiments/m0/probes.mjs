import {personalBody} from '../../src/human/personal.js'
import {solveLeg} from '../../src/families/lower-body/recruit.js'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import {prepareLimb} from '../../src/biomechanics/human/motor-limbs.js'
import {prepareTrunk} from '../../src/biomechanics/human/motor-column.js'
import {properties,bundles} from '../../src/biomechanics/human/leg/index.js'
import {scaledLeg} from '../../src/biomechanics/human/leg/scaled.js'
import {sample} from '../../src/biomechanics/human/column.js'
import {compile,createSession} from '../../packages/engine/index.js'
import {taskFor} from '../../src/tasks/lifts.js'
import squat from '../../src/motions/squat/index.js'
import pull from '../../src/motions/deadlift/index.js'
import bench from '../../src/motions/bench/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const out=(probe,data)=>console.log(JSON.stringify({probe,...data},(_,v)=>typeof v==='number'?+v.toFixed(7):v))
function hold(m,kg=100,pose=m.initial,idx=30,profile={}){
 const trial=recordTrial(m,m.makePreset(pose),profile,kg)
 trial.frames=[0,.05,.1].map(seconds=>({...structuredClone(trial.frames[idx]),seconds}))
 return trial
}
function analyze(key,m,t){
 try{
  const f=[...analyzeTrial(m,t)][1]
  const {motor:b,inverse:d}=f.simulation
  const forces=contacts=>Object.fromEntries(['foot','hand','back'].map(k=>[k,contacts.filter(c=>c.id.startsWith(k)).reduce((n,c)=>n+c.forceN[1],0)]))
  out(key,{error:f.error??null,gapNm:b?.unmet,hip:f.personalQ.l[0],limited:b?.l.limited,
    gripGapMM:f.gripGap*1000,supportN:forces(d.contacts??[]),onBarN:forces(d.grip.contacts),plateN:d.plate.forceN[1],
    maxGripN:Math.max(...d.grip.contacts.filter(c=>c.id.startsWith('hand')).map(c=>Math.hypot(...c.forceN))),
    offAxisNm:b&&Math.max(...b.spine.discs.map(c=>Math.hypot(...c.offAxisNm))),
    ankleY:f.joints.foot_l.world[1],barY:f.equipment.bar.position[1],leftKnee:b?.l.joints.shin.total})
  return f
 }catch(e){out(key,{rejected:e.message})}
}
const original=hold(squat)
const mid=analyze('reference',squat,original)
for(const [id,change] of [
 ['hover',r=>{r.root[1]+=.3;r.bar.position[1]+=.3}],
 ['splitGrip',r=>{r.bar.position[1]+=.2}],
 ['zeroBarQuaternion',r=>{r.bar.rotation=[0,0,0,0]}],
 ['nonUnitRoot',r=>{r.rotations.root=r.rotations.root.map(v=>v*1.1)}]
]){
 const c=structuredClone(original)
 c.frames.forEach(change)
 analyze(id,squat,c)
}
analyze('asymmetric',squat,hold(squat,100,'left'))
const atTop=hold(pull,100,'standard',30)
analyze('top',pull,atTop)
for(const row of atTop.frames){row.plateMeasured=true;row.plateN=250}
analyze('noncontactPlates',pull,atTop)
analyze('gripLimit',pull,hold(pull,130,'standard',30,{power:2}))
analyze('bench',bench,hold(bench))
for(const [m,id] of [[squat,'squat'],[bench,'bench'],[pull,'deadlift']]){
 const f=[...analyzeTrial(m,hold(m))][1],o={task:taskFor(id),unified:true,power:1}
 const blocks=['l','r'].flatMap(s=>prepareLimb(f,s,o).blocks).concat(prepareTrunk(f,o).block)
 const ids=blocks.flatMap(b=>b.ids)
 out('topology-'+id,{axes:blocks.map(b=>b.axes.length),paths:blocks.map(b=>b.ids.length),unique:new Set(ids).size,
   acrossBlocks:[...new Set(ids.filter((v,i)=>ids.indexOf(v)!==i))],
   acrossAxes:blocks.map(b=>b.arms.filter(a=>a.filter(Math.abs).length>1).length)})
}
const g=t=>sample({pitch:0,spine:{pelvis:0},flex:{lumbar:0,thoracic:t}})
out('thoracicClamp',{maxDiff18vs30:Math.max(...Array.from({length:102},(_,i)=>Math.abs(g(18)(i)-g(30)(i))))})
// Compare signed hip moment arm against the derivative of the deployed path length.
for(const [key,s] of [['base',mid.personal.scale],['long',personalBody({thigh:1.05,torso:.96}).personal.scale]]){
 out('scale-'+key,s)
 const errors=[]
 const at=x=>{
  const q=[x,-19,109,15],l=properties(q,true)
  scaledLeg(l,q,s)
  return l
 }
 for(let x=91.25;x<144;x+=2.5){
  const a=at(x),lo=at(x-.01),hi=at(x+.01)
  a.arms.forEach(([r],i)=>{
   if(!r)return
   const derivative=(lo.pathLengths[i]-hi.pathLengths[i])*180/Math.PI/.02
   errors.push({name:bundles[i],x,armMM:1000*r,derivativeMM:1000*derivative,diffMM:1000*Math.abs(r-derivative)})
  })
 }
 errors.sort((a,b)=>a.diffMM-b.diffMM)
 out('virtualWork-'+key,{n:errors.length,p95:errors[Math.floor(.95*errors.length)].diffMM,max:errors.at(-1)})
}
const make=(n,initial)=>createSession(compile({schema:'motionlab.body/1',id:'probe'},
 {schema:'motionlab.task/1',id:'same',duration:1,pose:()=>({n}),loads:()=>({})}),initial)
try{make(2).restore(make(1,{index:1,seconds:.1,history:{value:42}}).snapshot());out('snapshot',{accepted:true})}catch(e){out('snapshot',{accepted:false,error:e.message})}
// Challenge the static reference path independently of any specific lift.
const one={arms:bundles.map((_,i)=>[i?0:.05]),capacity:bundles.map(()=>100),passive:bundles.map(()=>0),demand:[25]}
for(const fixedCapacity of [false,true]){
 const r=solveLeg(one,{power:1,fixedCapacity})
 out('strength-'+fixedCapacity,{error:r.error??null,gain:r.gain,activeN:r.y?.[0],displayFraction:r.x?.[0],nominalN:250})
}
const offset=structuredClone(original)
for(const r of offset.frames)r.bar.centerOfMass=r.bar.position.map((x,j)=>j===0?x+.04:x)
const biased=analyze('unevenBar',squat,offset)
if(biased)out('barWrench',{hands:biased.simulation.inverse.grip.contacts.map(c=>[c.id,c.forceN,c.coupleNm])})
const constrained=structuredClone(original)
for(const r of constrained.frames)r.flex={lumbar:0,thoracic:30}
analyze('thoracic30',squat,constrained)
const effort={...bench.makePreset(bench.initial),effort:{left:60,spread:15,muscle:'major',side:'l',capacity:40,fixedCapacity:true}}
const standard=recordTrial(bench,bench.makePreset(bench.initial),{},100)
const change=recordTrial(bench,effort,{},100)
out('benchEffort',{trialIdentical:JSON.stringify(standard)===JSON.stringify(change),recorded:Object.keys(change)})
const neutral=recordTrial(bench,{...effort,effort:{...effort.effort,left:50,spread:0,capacity:100}}, {},100)
const restricted=recordTrial(bench,{...effort,effort:{...effort.effort,left:50}}, {},100)
out('benchControls',{fixedLeft50SameTrial:JSON.stringify(neutral)===JSON.stringify(restricted),
  centered:neutral.frames[30].bar.centerOfMass,biased:change.frames[30].bar.centerOfMass})
for(const m of [squat,pull]){
 const subject=personalBody({kg:97,power:2}),p=m.makePreset(m.initial),model=m.createModel(subject)
 try{
  const f=model.solve(p,.5,{kg:130,massKg:130,motor:true,inverse:false,muscles:false,column:true})
  const d=[...analyzeTrial(m,hold(m,130,m.initial,30,{kg:97,power:2}))][1].simulation.inverse
  out('mass-'+m.id,{poseKg:f.contact.bodyKg,poseBarKg:f.equipment.bar.massKg,replayTotalKg:d.contacts.reduce((n,c)=>n+c.forceN[1],0)/9.81})
 }finally{model.local?.dispose()}
}
