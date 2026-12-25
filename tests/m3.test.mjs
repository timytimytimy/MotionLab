import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {compileHuman} from '../src/simulation/contract.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const long={height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03}
const near=(x,y,t=1e-6)=>assert.ok(Math.abs(x-y)<t,[x,y])
import {controls} from '../src/simulation/contract.js'
import {calibration,legStrength} from '../src/biomechanics/human/strength.js'
import {unit} from '../src/biomechanics/human/leg/contractile.js'
import {wristPaths,cuffPaths} from '../src/biomechanics/human/upper-paths.js'
import {Quaternion,Vector3} from 'three'
import squat from '../src/motions/squat/index.js'
import bench from '../src/motions/bench/index.js'
test('measured moments replace prior gains only on measured families',()=>{
 for(const capacityMode of ['reference','size']){
  const p=compileHuman(long).personal
  const cal=calibration(p,capacityMode)
  for(const [key,c] of Object.entries(cal)){
   const target=c.Nm*.72
   const f=legStrength(p,{...controls({capacityMode,[key]:target}),power:.85})
   const g=legStrength(p,{...controls({capacityMode,[key]:target}),power:1.2})
   for(const i of c.indices){near(c.torque(f[i]),target);near(f[i],g[i])}
   assert.ok(f.some((v,i)=>v!==g[i]))
  }
 }
 assert.throws(()=>controls({kneeMVC:NaN}))
 assert.throws(()=>controls({weighting:'squat'}))
})
test('fatigue and loss of active capacity do not erase passive force',()=>{
 const u=unit(26,.345,.22,.09,1000,1000,1000),v=unit(26,.345,.22,.09,0,1000,1000)
 assert.ok(v.idle>0)
 near(v.full,u.idle)
 const f=u.force(.4,1.22,.05)
 near(u.read(f,.5,1.22,.05).activation,.8)
 assert.ok(f>v.full&&f<u.force(.8,1.22,.05))
})
test('wrist excursion agrees with instantaneous arms bilaterally and cuff has four groups',()=>{
 const scale=compileHuman(long).personal.scale
 for(const side of [-1,1]){
  const fore=[0,-1,0],axis=[0,0,1],rot=new Quaternion(.21,.08,-.14,.91).normalize()
  const at=q=>wristPaths(q,fore,axis,side,scale)
  for(const [j,v] of [[side,0,0],axis].entries()){
   const step=x=>at(new Quaternion().setFromAxisAngle(new Vector3(...v),x).multiply(rot))
   const a=step(-1e-5),b=step(1e-5)
   at(rot).forEach((w,i)=>near(w.arms[j],(a[i].length-b[i].length)/2e-5,1e-8))
  }
  const s=side===1?'l':'r'
  const cuff=cuffPaths({['scapula_'+s]:{orientation:[0,0,0,1]}},s,scale,fore,axis,[side,0,0])
  assert.equal(new Set(cuff.map(x=>x.group)).size,4)
  assert.equal(cuff.length,8)
 }
})
test('peak V70 frame, same geometry and F0 across both objectives, tendon virtual work',()=>{
 function run(weighting){
  const t=recordTrial(squat,squat.makePreset('left'),long,100,61,{weighting})
  // Hold the V70 wrench fixed so the two cost functions see identical demand.
  for(const f of analyzeTrial(squat,t,{joint:false})){
   assert.ok(!f.error&&f.simulation.inverse.closure.balanced)
   const {fibers,patella,target}=f.simulation.motor.l
   for(const v of Object.values(fibers))near(v.errorN,0,.001)
   near(patella.deltaNm,0)
   if(f.index===18){
    near(target[2],-240.58938,.001)
    near(fibers.vaslat.f0,6322.526,.01)
    assert.ok(patella.ratio>.4&&patella.ratio<1.2)
    return fibers.vaslat.forceN
   }
  }
 }
 const volume=run('volume'),equal=run('activation')
 assert.ok(volume>0&&volume<10141&&Math.abs(equal-volume)>.01)
})
test('V70 input migrates, original neutral bench remains feasible',()=>{
 const t=structuredClone(recordTrial(bench,bench.makePreset('neutralScapula'),{},100))
 t.spec.model=t.spec.environment.revision='studio-si/3'
 t.spec.solver='NE-Clarabel/3'
 for(const k of ['capacityMode','weighting','kneeMVC','ankleMVC','hipMVC'])delete t.controls[k]
 for(const f of analyzeTrial(bench,t))assert.ok(f.feasible&&f.provenance.migrated)
})
test('reference asymmetric pull retains complete feasible contacts',async()=>{
 const pull=(await import('../src/motions/deadlift/index.js')).default
 for(const f of analyzeTrial(pull,recordTrial(pull,pull.makePreset('left'),{},100))){
  const d=f.simulation.inverse
  assert.ok(!f.error&&d.closure.balanced&&d.grip.residual.balanced&&d.residual.balanced)
 }
})
