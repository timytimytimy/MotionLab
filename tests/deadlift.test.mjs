import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector3,Quaternion} from 'three'
import {bodyProfile} from '../src/human/body.js'
import {encode,decode} from '../src/core/motion.js'
import conventional from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'

const V=a=>new Vector3(...a)
const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-7,[x,y])
function worldQ(f,id){
 const b=f.joints[id],q=new Quaternion(...b.rotation)
 return b.parent?q.premultiply(worldQ(f,b.parent)):q
}
for(const motion of [conventional,sumo]){
 const model=motion.createModel(),profile=bodyProfile()
 test(motion.id+' • contact closure, bilateral external moments and fixed feet for every preset',()=>{
  for(const key of Object.keys(motion.presets)){
   const p=motion.makePreset(key)
   const start=model.solve(p,0)
   near(start.metrics.height,22.5)
   for(let i=0;i<=100;i++){
    const t=i/100,f=model.solve(p,t),bar=V(f.equipment.bar.position)
    assert.equal(f.motionId,motion.id)
    near(f.metrics.height,model.measure(p,1-t).height)
    const {body,plateN,shear}=f.contact
    let sum=plateN-981,moment=bar.clone().cross(V([0,plateN-981,0]))
    for(const [kg,com] of body){
     sum-=kg*9.81
     moment.add(com.clone().cross(V([0,-kg*9.81,0])))
    }
    assert.ok(plateN>=-1e-8&&plateN<=981)
    if(bar.y>.225001)near(plateN,0)
    for(const s of ['l','r']){
     const j=id=>V(f.joints[id+'_'+s].world)
     const palm=V(profile.palms[s]).applyQuaternion(worldQ(f,'hand_'+s)).add(j('hand'))
     const grip=bar.clone();grip.x+=(s==='l'?1:-1)*p.grip/200
     near(palm.distanceTo(grip),0)
     for(const id of ['foot','toes'])near(j(id).distanceTo(V(start.joints[id+'_'+s].world)),0)
     near(j('foot').distanceTo(j('shin')),profile.dimensions.shin)
     near(j('thigh').distanceTo(j('shin')),profile.dimensions.thigh)
     const {point,forceN}=f.support[s].contacts[0]
     assert.ok(forceN[1]>0)
     sum+=forceN[1];moment.add(V(point).cross(V(forceN)))
     assert.ok(shear<=.5*forceN[1]+1e-8)
     near(forceN[0],s==='l'?-shear:shear)
     assert.ok(f.contact.along>=-.06500001&&f.contact.along<=.185&&f.contact.medial<=.045)
     for(const [joint,bone] of [['hip','thigh'],['knee','shin'],['ankle','foot']])
      near(f.metrics[s][joint],Math.abs(f.support[s].contacts.filter(c=>c.path.includes(joint))
       .reduce((v,c)=>v+V(c.point).sub(j(bone)).cross(V(c.forceN)).x,0)))
    }
    near(sum,0);near(moment.length(),0)
   }
  }
 })
 test(motion.id+' • full parameter corners start on floor, lift continuously, clear shanks and finish centered',()=>{
  for(let mask=0;mask<2**motion.fields.length;mask++){
   const p=Object.fromEntries(motion.fields.map((k,i)=>[k.key,k.options?k.options[(mask>>i)&1].value:mask&(1<<i)?k.min:k.max]))
   let prev
   for(let i=0;i<=100;i++){
    const g=model.geometry(p,.46*i/100)
    if(i===0){near(g.bar.y,.225);near(g.hip.y,p.hip/100);near(g.bar.z,p.distance/100)}
    else {assert.ok(g.bar.y>=prev.y);assert.ok(g.bar.distanceTo(prev)<.025)}
    for(const {K,A} of Object.values(g.legs)){
     const u=Math.min(1,(g.bar.y-A.y)/(K.y-A.y))
     assert.ok(Math.hypot(g.bar.z-K.z*u,Math.max(0,g.bar.y-K.y))>.037)
    }
    prev=g.bar
   }
   near(model.solve(p,.5).metrics.left,50)
  }
 })
 test(motion.id+' • left/right symmetry, high hip and parameter roundtrip',()=>{
  const p=motion.makePreset(motion.initial)
  const a=model.measure({...p,shift:3},0),b=model.measure({...p,shift:-3},0)
  assert.ok(a.left>50);near(a.left+b.left,100);near(a.l.hip,b.r.hip)
  assert.ok(model.measure(motion.makePreset('high'),0).pitch>model.measure(p,0).pitch)
  const saved=encode(motion,p,.32)
  assert.deepEqual(decode(motion,saved).parameters,p)
  assert.throws(()=>decode(motion===sumo?conventional:sumo,saved))
  for(const change of [{stance:15},{toe:NaN},{shift:5},{grip:40.2}])
   assert.throws(()=>encode(motion,{...p,...change}))
 })
}
test('C10 • distinct stance, grip, starting pitch and excursion',()=>{
 const shape=m=>{
  const model=m.createModel(),p=m.makePreset(m.initial)
  return {...p,pitch:model.measure(p,0).pitch,top:model.measure(p,.5).height}
 }
 const a=shape(conventional),b=shape(sumo)
 assert.ok(a.grip>a.stance&&b.grip<b.stance)
 assert.ok(a.pitch>b.pitch&&a.top>b.top)
})

test('P0 • plate transfer, full support and signed moments during early lift',()=>{
 const demand=[]
 for(const motion of [conventional,sumo]){
  const m=motion.createModel()
  for(const key of motion.menu[0].ids){
   const p=motion.makePreset(key)
   const start=m.solve(p,motion.start,{mode:'capacity'})
   assert.ok(m.solve(p,0).contact.plateN>0)
   near(start.contact.plateN,0)
   near(start.metrics.height,22.5)
   for(const side of ['l','r']){
    const leg=start.simulation.recruitment[side],v=start.metrics[side]
    assert.ok(v.kneeExtension>0&&leg.sums[1]>0)
    near(v.hipAngle,v.q[0]);near(v.spread,-v.q[1])
    assert.equal(leg.limited.length,0)
    assert.ok(m.solve(p,.5).metrics[side].kneeExtension<0)
   }
  }
  demand.push([.04,.08,.12,.15].map(t=>m.measure(motion.makePreset('standard'),t).l))
 }
 for(let i=0;i<4;i++){
  const [c,s]=demand.map(row=>row[i])
  assert.ok(c.hip>s.hip&&s.kneeExtension>c.kneeExtension&&c.kneeExtension>0)
 }
})

for(const m of [conventional,sumo])test(m.id+' • loaded COM, initial posterior chain and V47 replay',()=>{
 const model=m.createModel(),p=m.makePreset('standard'),old=m.makePreset('legacy')
 const {track,kneeStart,...prior}=old
 assert.deepEqual(m.validate({parameters:prior}),old)
 assert.ok(p.hip>old.hip)
 const before=model.muscleAt(old,m.start,'l'),after=model.muscleAt(p,m.start,'l')
 for(const i of [0,2])assert.ok(after.sums[i]>before.sums[i])
 const start=model.geometry(p,m.start)
 const z=g=>g.contact.body.reduce((s,[mass,c])=>s+mass*c.z,100*g.bar.z)/175.337
 for(let i=0;i<=500;i++){
  const t=i/500,g=model.geometry(p,t)
  near(z(g)*100,model.measure(p,t).systemZ)
  assert.ok(Math.abs(z(g)-z(start))<.0001)
  if(g.bar.y<=g.legs.l.K.y)assert.ok(Math.abs(g.bar.z-start.bar.z)<.005)
 }
})

for(const motion of [conventional,sumo])test(motion.id+' • regional flexion, disc balance, grip and whole-body response',()=>{
 const model=motion.createModel(),p=motion.makePreset('standard'),profile=bodyProfile()
 const lift=(lumbar,thoracic)=>model.solve({...p,lumbar,thoracic},.04)
 const neutral=lift(0,0),low=lift(24,0),upper=lift(0,18),both=lift(24,18)
 for(const [a,i] of [[low,1],[upper,3]]){
  assert.ok(a.discs[i].tension>0)
  assert.equal(a.discs[i===1?3:1].tension,0)
  for(const g of [0,1,2,19])assert.notEqual(a.simulation.recruitment.l.sums[g],neutral.simulation.recruitment.l.sums[g])
 }
 const flex={...p,lumbar:24,thoracic:18}
 const legacy={...p}
 delete legacy.lumbar;delete legacy.thoracic
 assert.deepEqual(motion.validate({parameters:legacy}),p)
 assert.deepEqual(decode(motion,encode(motion,flex,.04)).parameters,flex)
 // Each strategy holds its own initial COM, even at lockout.
 assert.deepEqual(model.solve(flex,.5).stack,model.solve(p,.5).stack)
 assert.ok(model.solve(flex,.5).discs.every(d=>d.tension===0))
 near(both.stack.chest-both.stack.pelvis-(neutral.stack.chest-neutral.stack.pelvis),42*Math.PI/180)
 for(let j=0;j<=100;j++){
  const t=j/100,f=model.solve(flex,t,{mode:'capacity'})
  assert.ok(f.simulation.support.residual.balanced)
  assert.ok(f.simulation.recruitment.l.sums.every(Number.isFinite),'frame '+j)
  for(const d of f.discs)near(d.active+d.passive+d.pressure,d.moment)
  for(const metric of motion.display.discMetrics)near(metric.read(f),metric.curve(flex,t,model))
  for(const s of ['l','r']){
   const grip=V(f.equipment.bar.position)
   grip.x+=(s==='l'?1:-1)*p.grip/200
   near(V(profile.palms[s]).applyQuaternion(worldQ(f,'hand_'+s)).add(V(f.joints['hand_'+s].world)).distanceTo(grip),0)
  }
 }
})

for(const motion of [conventional,sumo])test(motion.id+' • 骨盆后倾按目标反求腰屈，锁定复位且不松杠',async()=>{
 const model=motion.createModel(),profile=bodyProfile()
 const {responseSpec}=await import('../src/tasks/lifts.js')
 const p=motion.makePreset('standard'),tilt={...p,posteriorTilt:8}
 const solve=(p,t)=>model.solve(p,t,{motor:true,muscles:false,inverse:false})
 try{
  const {posteriorTilt,...old}=p
  assert.deepEqual(motion.validate({parameters:old}),p)
  assert.deepEqual(decode(motion,encode(motion,tilt,.04)).parameters,tilt)
  assert.throws(()=>motion.validate({parameters:{...p,posteriorTilt:13}}))
  const start=solve(tilt,.04)
  const moved=solve(responseSpec(motion.task,tilt,start).pose([0,0,0,0]),.04)
  near(start.stack.pelvis,moved.stack.pelvis)
  near(moved.equipment.bar.position[1],.225)
  assert.ok(start.columnPose.flex.lumbar>8&&start.columnPose.flex.lumbar<24)
  near(start.columnPose.flex.thoracic,0)
  let last=8
  for(let i=0;i<=100;i++){
   const t=i/100,a=solve(p,t),b=solve(tilt,t)
   const turn=(a.stack.pelvis-b.stack.pelvis)*180/Math.PI
   near(turn,b.metrics.posteriorTilt)
   if(t<=.04||t>=.96){
    near(turn,8)
    near(b.equipment.bar.position[1],.225)
    near(b.equipment.bar.position[2],p.distance/100)
   }
   if(t>=.46&&t<=.54)near(turn,0)
   assert.ok(i<=50?turn<=last+1e-7:turn>=last-1e-7)
   last=turn
   for(const side of ['l','r']){
    const grip=V(b.equipment.bar.position)
    grip.x+=(side==='l'?1:-1)*p.grip/200
    const palm=V(profile.palms[side]).applyQuaternion(worldQ(b,'hand_'+side)).add(V(b.joints['hand_'+side].world))
    near(palm.distanceTo(grip),0)
    near(V(a.joints['foot_'+side].world).distanceTo(V(b.joints['foot_'+side].world)),0)
   }
  }
  const limit=solve({...tilt,lumbar:22,thoracic:10},.04)
  near(limit.columnPose.flex.lumbar,24)
  near(limit.columnPose.flex.thoracic,10)
  assert.ok(limit.metrics.posteriorTilt>0&&limit.metrics.posteriorTilt<8)
 }finally{model.local.dispose()}
})
