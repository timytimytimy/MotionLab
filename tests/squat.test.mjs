import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector3,Quaternion} from 'three'
import squat from '../src/motions/squat/index.js'
import {bodyProfile} from '../src/human/body.js'
import {decode,encode} from '../src/core/motion.js'
import {bend} from '../src/kinematics/two-link.js'
const near=(x,y,tol=1e-7)=>assert.ok(Math.abs(x-y)<tol,[x,y])
const V=a=>new Vector3(...a)
const base=squat.makePreset('high')
const sides=['l','r']
function worldQ(f,id){
 const b=f.joints[id],q=new Quaternion(...b.rotation)
 return b.parent?q.premultiply(worldQ(f,b.parent)):q
}
test('C9 • contacts, hand closure, tibia/femur, symmetry and moment balance across every preset',()=>{
 const model=squat.createModel(),profile=bodyProfile()
 for(const key of Object.keys(squat.presets)){
  const p=squat.makePreset(key)
  const start=model.solve(p,0)
  for(let i=0;i<=100;i++){
   const frame=model.solve(p,i/100),bar=frame.equipment.bar
   let total=0,moment=0
   for(const s of sides){
    const j=id=>V(frame.joints[id+'_'+s].world)
    const {points,contacts}=frame.support[s],{point,forceN}=contacts[0]
    const palm=V(profile.palms[s]).applyQuaternion(worldQ(frame,'hand_'+s)).add(j('hand'))
    const grip=V(bar.position);grip.x+=(s==='l'?1:-1)*p.grip/200
    near(palm.distanceTo(grip),0)
    near(j('foot').distanceTo(V(start.joints['foot_'+s].world)),0)
    near(j('toes').distanceTo(V(start.joints['toes_'+s].world)),0)
    near(j('foot').distanceTo(j('shin')),profile.dimensions.shin)
    near(j('thigh').distanceTo(j('shin')),profile.dimensions.thigh)
    for(const [name,bone] of [['hip','thigh'],['knee','shin'],['ankle','foot']]){
     near(j(bone).distanceTo(V(points[name])),0)
     const signed=contacts.filter(c=>c.path.includes(name)).reduce((m,c)=>m+(j(bone).z-c.point[2])*c.forceN[1],0)
     near(frame.metrics[s][name],Math.abs(signed))
    }
    assert.ok(forceN[1]>0)
    near(point[2],frame.contact.body.reduce((n,[kg,p])=>n+kg*p.z,100*bar.position[2])/175.337)
    total+=forceN[1];moment+=(point[0]-bar.position[0])*forceN[1]
    near(frame.metrics[s].kneeAngle,model.measure(p,1-i/100)[s].kneeAngle)
   }
   near(total,175.337*9.81)
   near(moment,frame.contact.body.reduce((n,[kg,p])=>n+kg*(p.x-bar.position[0])*9.81,0))
   assert.ok(frame.simulation.support.residual.balanced)
   if(!p.shift)near(frame.metrics.left,50)
   assert.equal(frame.simulation.recruitment.status,'ok')
  }
 }
})
test('C9 • corners of all eight ranges, both bar heights and extreme grips',()=>{
 const model=squat.createModel()
 for(let mask=0;mask<256;mask++){
  const p=Object.fromEntries(squat.fields.map((f,i)=>{
   const max=(mask>>i)&1
   return [f.key,f.options?f.options[max].value:max?f.max:f.min]
  }))
  for(let j=0;j<=60;j++){
   const g=model.geometry(p,j/120)
   assert.ok([...g.bar.toArray(),g.pitch,...g.legs.l.K.toArray(),...g.legs.r.K.toArray()].every(Number.isFinite))
   for(const s of sides)assert.ok(g.legs[s].share>0&&g.legs[s].share<100)
  }
  const f=model.solve(p,.5)
  for(const joint of Object.values(f.joints))near(Math.hypot(...joint.rotation),1)
 }
})
test('C9 • shifting the bar reverses support shares, forward knee moves the knee lever, rack height changes torso',()=>{
 const model=squat.createModel()
 const at=patch=>model.measure({...base,...patch},.5)
 const a=at({shift:5}),b=at({shift:-5})
 assert.ok(a.left>50);near(a.left+b.left,100)
 for(const k of ['hip','knee','ankle'])near(a.l[k],b.r[k])
 assert.ok(at({shin:42}).l.knee>at({}).l.knee)
 assert.ok(at({rack:'low'}).pitch>at({}).pitch)
 const g=model.geometry({...base,depth:90},.5)
 near(g.hip.y,g.legs.r.K.y)
 assert.ok(at({balance:0}).l.ankle>0) // Body COM and bar projection are distinct.
})
test('C9 • saved poses, validation, no cross-package loads or silent segment stretching',()=>{
 assert.deepEqual(decode(squat,encode(squat,base,.25)).parameters,base)
 for(const change of [{stance:15},{rack:'unknown'},{grip:67.2},{shift:7},{toe:NaN}])
  assert.throws(()=>encode(squat,{...base,...change}))
 assert.throws(()=>decode(squat,{...encode(squat,base),motionId:'bench'}))
 assert.throws(()=>bend(V([0,0,0]),V([3,0,0]),1,1,V([0,1,0])))
})

test('骨盆眨眼 · 下降末段腰屈，保持脚、握杠、杠心投影和胸椎相对曲度',()=>{
 const model=squat.createModel(),profile=bodyProfile()
 const rad=Math.PI/180
 try{
  for(const rack of ['high','low']){
   const p=squat.makePreset(rack)
   const frames=(t,wink)=>model.solve({...p,wink},t,{motor:true,muscles:false,inverse:false})
   for(const peak of [12,20]){
    let prev=0
    for(let i=0;i<=60;i++){
     const t=i/60,a=frames(t,0),b=frames(t,peak)
     const L=b.columnPose?.flex.lumbar??0
     if(t<=.28||t>=.72){
      near(L,0)
      near(a.stack.pelvis,b.stack.pelvis)
     }
     if(t>=.46&&t<=.54)near(L,peak)
     assert.ok(i<=30?L>=prev-1e-8:L<=prev+1e-8)
     prev=L
     near(b.stack.chest-b.stack.pelvis-(a.stack.chest-a.stack.pelvis),L*rad)
     near(b.metrics.pitch*rad,b.stack.chest)
     if(i===30){
      assert.ok(b.stack.pelvis<frames(.29,peak).stack.pelvis)
      assert.ok(a.stack.pelvis-b.stack.pelvis>peak*rad/2)
     }
     const bar=b.equipment.bar.position
     near(bar[2],a.equipment.bar.position[2])
     for(const side of sides){
      for(const k of ['thigh','shin','foot','toes']){
       const key=k+'_'+side
       near(V(a.joints[key].world).distanceTo(V(b.joints[key].world)),0)
      }
      const hand='hand_'+side
      const palm=V(profile.palms[side]).applyQuaternion(worldQ(b,hand)).add(V(b.joints[hand].world))
      const grip=V(bar);grip.x+=(side==='l'?1:-1)*p.grip/200
      near(palm.distanceTo(grip),0)
     }
    }
   }
  }
 }finally{model.local.dispose()}
})
