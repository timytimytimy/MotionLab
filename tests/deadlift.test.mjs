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
    let sum=0,moment=0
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
     sum+=forceN[1];moment+=(point[0]-bar.x)*forceN[1]
     for(const [joint,bone] of [['hip','thigh'],['knee','shin'],['ankle','foot']])
      near(f.metrics[s][joint],Math.abs(j(bone).z-bar.z)*forceN[1])
    }
    near(sum,981);near(moment,0)
   }
  }
 })
 test(motion.id+' • full parameter corners start on floor, lift continuously, clear shanks and finish centered',()=>{
  for(let mask=0;mask<2**motion.fields.length;mask++){
   const p=Object.fromEntries(motion.fields.map((k,i)=>[k.key,mask&(1<<i)?k.min:k.max]))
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
