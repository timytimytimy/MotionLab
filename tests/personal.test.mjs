import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {sampleLoads} from '../src/simulation/timeline.js'
import {personalBody} from '../src/human/personal.js'
import {segments} from '../src/biomechanics/human/segments.js'
import demo from '../src/motions/elbow-demo/index.js'
import '../experiments/d12/check.mjs'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const profile={thigh:1.04,shin:.98,upper:1.03,lower:.96,hip:1.02,shoulder:.96,torso:.98}
const dist=(a,b)=>Math.hypot(...a.map((v,j)=>v-b[j]))
test('不等间隔二次运动，端点单侧加速度和转动惯量',()=>{
 const rows=[0,.029,.074,.114,.141,.184,.23].map(t=>({seconds:t,parts:[{
  name:'mass',m:2,pos:[3*t*t,t,0],q:[0,0,Math.sin(.5*t*t),Math.cos(.5*t*t)],I:[1,1,1]}]}))
 for(let i=0;i<rows.length;i++){
  const [v]=sampleLoads(rows,i)
  assert.ok(dist(v.forceN,[12,19.62,0])<1e-6)
  assert.ok(Math.abs(v.coupleNm[2]-2)<1e-6)
 }
})
test('缺测或跨动作拒绝，原始旋转和时间有效',()=>{
 const t=recordTrial(demo,demo.makePreset(demo.initial),{},4,7)
 const run=trial=>[...analyzeTrial(demo,trial)]
 for(const change of [r=>r.seconds=0,r=>delete r.rotations.hand_l,r=>r.rotations.shin_l=[1,1,0,0],r=>r.offsets.shin_l=[0,0,0]]){
  const copy=structuredClone(t);change(copy.frames[1]);assert.throws(()=>run(copy))
 }
 assert.throws(()=>run({...t,motionId:'bench'}))
 const f=run(t)
 t.frames[3].rotations.forearm_l=t.frames[2].rotations.forearm_l
 t.frames[3].seconds+=.1
 const g=run(t)
 assert.ok(Math.abs(g[3].angle-f[3].angle)>10)
 assert.notEqual(f[3].simulation.motor.ledger[0].target,g[3].simulation.motor.ledger[0].target)
 assert.equal(g[3].seconds,t.frames[3].seconds)
})
for(const id of ['squat','bench','deadlift','sumo-deadlift','elbow-demo'])test(id+' 同质量异体型与 JSON 回读',async()=>{
 const motion=(await import('../src/motions/'+id+'/index.js')).default
 const run=person=>{
  const trial=recordTrial(motion,motion.makePreset(motion.initial),person,id==='elbow-demo'?5:100,13)
  const data=JSON.stringify(trial)
  const rows=[...analyzeTrial({id},JSON.parse(data))]
  const {dimensions:d,personal:b}=personalBody(person)
  for(const f of rows){
   const at=k=>f.joints[k+'_l'].world
   assert.ok(Math.abs(dist(at('thigh'),at('shin'))-d.thigh)<1e-6)
   assert.ok(Math.abs(dist(at('forearm'),at('hand'))-d.lower)<1e-6)
   const {motor,inverse}=f.simulation
   assert.ok(motor&&motor.forces.every(Number.isFinite),f.error)
   for(const a of motor.ledger)assert.ok(Math.abs(a.target-a.muscle-a.preload-a.error)<1e-5)
   if(f.equipment.bar){
    assert.ok(inverse.closure.balanced)
    assert.ok(Math.abs(segments(f,{grip:trial.gripM*100}).slice(0,-1).reduce((a,v)=>a+v.m,0)-b.mass.kg)<1e-6)
   }
  }
  return rows[4].simulation.motor
 }
 const a=run({}),b=run(profile)
 const key=id==='elbow-demo'?'biceps_brachii_long':id==='bench'?'pectoralis_major_sternocostal':'glmax1'
 const term=m=>m.ledger.flatMap(x=>x.terms).find(x=>x.id==='l.'+key)
 assert.notDeepEqual(a.l.attachments[key],b.l.attachments[key])
 assert.notEqual(term(a).length,term(b).length)
 assert.notEqual(term(a).arm,term(b).arm)
 const joint=['bench','elbow-demo'].includes(id)?'forearm':'shin'
 assert.ok(Math.abs(a.l.joints[joint].total-b.l.joints[joint].total)>.001)
})
