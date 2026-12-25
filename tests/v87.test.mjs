import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {Quaternion,Vector3} from 'three'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {fitTests} from '../src/biomechanics/human/angle-tests.js'
import {calibration} from '../src/biomechanics/human/strength.js'
import {loadAxes} from '../src/biomechanics/human/load-axes.js'
import {tissue} from '../src/biomechanics/human/column.js'
import {discSection} from '../src/biomechanics/human/section-load.js'
import {resolveLoad,axialInterval} from '../src/biomechanics/human/observables.js'
import {motor} from '../src/biomechanics/human/motor.js'
import {preferContact} from '../packages/engine/contact-choice.js'
import {compileHuman,controls} from '../src/simulation/contract.js'
import {createTrialSession,recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {detail,activity} from '../src/presentation/physiology-panel.js'
import hinge from '../src/motions/elbow-demo/index.js'
import squat from '../src/motions/squat/index.js'
import pull from '../src/motions/deadlift/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const near=(x,y,e=1e-6)=>assert(Math.abs(x-y)<e,x+' != '+y)
test('work equality and physical bound survive incomplete torque projection',()=>{
 const solve=w=>motor({arms:[[1,2]],target:[9,w],caps:[1],region:'elbow'},null,.01,
  {protectedRows:[false,true],project:true})
 const a=solve(1)
 near(a.forces[0],.5);near(a.error[0],8.5);near(a.error[1],0)
 const b=solve(4)
 near(b.forces[0],1);near(b.error[1],2)
})
test('unrelated thorax peak cannot veto correction at hip due to rounding',()=>{
 const b=(unmet,x)=>({unmet,ledger:[{axis:'T8/T9',error:unmet},{axis:'l.hip',error:x}]})
 assert(preferContact(b(32,29),b(32.000001,0),.1))
 assert(!preferContact(b(32,0),b(31.999999,29),.1))
 assert(!preferContact(b(.099,.099),b(.101,0),.1))
})
test('knee test recovers unseen angle and exposes conflicts without changing priors',()=>{
 const p=compileHuman({}).personal,c=calibration(p).kneeMVC
 const knee=[[0,40],[30,60],[75,90]].map(([h,k])=>[h,k,c.posture(h,k)(.9)])
 const r=fitTests(p,controls({tests:{knee}})).reports.knee
 near(r.heldOutRmse,0);near(r.value,c.torque(.9))
 knee[0][2]*=.5
 assert(fitTests(p,controls({tests:{knee}})).reports.knee.heldOutRmse>1)
 assert.throws(()=>controls({kneeMVC:200,tests:{knee}}))
})
test('rotate both pelvis and moment without changing hip generalized torques',()=>{
 const run=q=>{
  const v=a=>new Vector3(...a).applyQuaternion(q).toArray()
  const joints={pelvis:{orientation:q.toArray()}},rows={}
  for(const [k,pos] of Object.entries({thigh:[0,1,0],shin:[.2,.7,.5],foot:[.2,.1,.4],upper_arm:[0,2,0],forearm:[0,1,0],hand:[0,1,.4]})){
   joints[k+'_l']={world:v(pos)}
   rows[k+'_l']={momentNm:v([20,15,24])}
  }
  return loadAxes({personal:{},simulation:{inverse:{rows}},joints},'l').target
 }
 const a=run(new Quaternion()),b=run(new Quaternion().setFromAxisAngle(new Vector3(0,1,0),.64))
 near(a[0],b[0]);near(a[1],b[1])
})
test('fatigue integrates actual exposure and stops at terminal timestamp',()=>{
 const run=(prev,dt,exposureDt)=>motor({arms:[[1]],target:[50],caps:[100],region:'elbow'},prev,dt,
  {exactRates:true,exposureDt}).state
 const a=run(null,.02,.02),b=run(a,.02,.15),c=run(b,.15,0)
 near(b.fatigue[0],c.fatigue[0],1e-12)
 // Holding 50 N with a fatigued muscle requires slightly higher activation.
 const next=(f,t)=>{
  const drive=.00912*.5/(1-f),k=drive+.00094
  return drive/k+(f-drive/k)*Math.exp(-t*k)
 }
 near(b.fatigue[0],next(next(0,.02),.15),1e-10)
})
test('a bilateral drive floor modifies antagonist moments under unchanged elbow demand',()=>{
 const run=minimum=>{
  const trial=recordTrial(hinge,hinge.makePreset(hinge.initial),{},2,11,{drive:{axis:'elbow',minimum}})
  return [...analyzeTrial(hinge,trial)][5]
 }
 const a=run(0),b=run(.08)
 const p=f=>f.simulation.physiology.axes['l.elbow']
 assert(p(b).cancelled>p(a).cancelled)
 near(p(b).positive-p(b).negative,b.simulation.motor.ledger[0].muscle)
 near(a.simulation.motor.ledger[0].target,b.simulation.motor.ledger[0].target)
 assert(b.simulation.tissues.l.elbow)
 assert.throws(()=>controls({drive:{axis:'hip',minimum:1.2}}))
})
test('passive tangent and energy conjugacy in every section, disc similarity',()=>{
 for(let i=0;i<17;i++){
  const h=1e-4,r=h*Math.PI/180
  const p=x=>tissue(i,20+x*5,12+x*12)
  near((p(h).energyJ-p(-h).energyJ)/(2*r),p(0).passive)
  near((p(h).passive-p(-h).passive)/(2*r),p(0).tangent,1e-4)
  const a=discSection(i,800,3,.04),s=1.2,b=discSection(i,800*s*s,3*s**3,.04,s)
  for(const k of ['front','rear','mean','posteriorStretch'])near(a[k],b[k])
  near((a.front+a.rear)/2,a.mean)
 }
})
test('load decomposition conserves vector norm, including signed distraction',()=>{
 const f=resolveLoad([-4,3,0],[1,0,0])
 near(f.axial,-4);near(f.shear,3);assert.equal(f.ratio,null)
 near(axialInterval(f,0)[0],-4)
 const [lo,hi]=axialInterval(f,180)
 near(lo,-5);near(hi,5);assert.throws(()=>axialInterval(f,-1))
})
test('contact-independent airway limits invalidate L3 history and retain L2',()=>{
 const t=recordTrial(squat,squat.makePreset(squat.initial),{},20,7)
 const s=createTrialSession(),run=level=>[...s.analyze(squat,t,{level})]
 const a=run(4)[0]
 assert.match(detail(a,'l',true),/关节分力/)
 assert.match(activity(a.simulation.physiology.axes['l.hip']),/双向抵消/)
 for(const side of ['l','r'])for(const [k,id] of Object.entries({hip:'thigh',knee:'shin',shoulder:'upper_arm',elbow:'forearm'})){
  const v=a.simulation.tissues[side][k]
  near(Math.hypot(v.axial,v.shear),a.simulation.motor[side].joints[id].total)
 }
 const weak=structuredClone(t)
 weak.controls.breathing=[1,.1,1]
 const b=[...s.analyze(squat,weak,{level:3})][0]
 assert.equal(b.provenance.solve.reused,2)
 assert(b.issues.some(x=>x.code==='pressure-limited'))
 assert(b.simulation.motor.spine.air<a.simulation.motor.spine.air)
 assert(!b.simulation.tissues)
 assert.throws(()=>controls({breathing:[1,-1,1]}))
})
test('partial frame keeps muscles and withholds tissue display',()=>{
 const t=recordTrial(pull,pull.makePreset(pull.initial),{},100,9,{backLimit:50})
 const f=[...analyzeTrial(pull,t)].find(f=>f.validity==='partial')
 assert(f.simulation.motor.forces.length>0)
 assert.match(detail(f,'l',true),/部分解/)
 near(f.simulation.motor.spine.wall.error,0,.001)
})
import {historyQuality} from '../src/simulation/demand.js'
test('a later balanced frame retains uncertainty from earlier incomplete recruitment',()=>{
 const ok=Object.freeze({validity:'experimental'})
 assert.deepEqual(historyQuality([ok,{validity:'partial'},ok,{error:'invalid'},ok]),
  ['continuous','partial','conditional','invalid','conditional'])
 assert.deepEqual(historyQuality([ok]),['continuous'])
})
