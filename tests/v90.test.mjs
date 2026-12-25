import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {grasp,assignAxial,gripLever} from '../src/biomechanics/human/grasp.js'
import {centreOffset} from '../src/biomechanics/human/shoulder-frame.js'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {detail} from '../src/presentation/physiology-panel.js'
import bench from '../src/motions/bench/index.js'
import deadlift from '../src/motions/deadlift/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
test('native cuff stations and scapula-local head transport',()=>{
 const cuff=JSON.parse(readFileSync('src/biomechanics/human/cuff.json'))
 assert.equal(Object.values(cuff).flat().length,8)
 assert.deepEqual(cuff.infraspinatus[0][2],[-.06579219,-.0488165,-.09406967])
 const g={apAxis:[0,1,0],up:[-1,0,0]}
 assert.deepEqual(centreOffset(g,[1,-.5]),[.0005,.001,0])
 assert.deepEqual(centreOffset(g,null),[0,0,0])
})
test('an oblique shaft carries equal opposite internal loads, independent of common acceleration',()=>{
 const hands=['l','r'].map((s,i)=>({id:'hand-'+s,point:[.4*i,.3*i,0],forceN:[10,150,15]}))
 for(const v of [-40,0,90]){
  const pair=assignAxial(hands,v)
  assert.ok(Math.abs(grasp(pair).axialN-v)<1e-8)
  pair[0].forceN.forEach((f,j)=>assert.ok(Math.abs(f+pair[1].forceN[j]-2*hands[0].forceN[j])<1e-8))
 }
})
test('V89 trial migration, full bilateral moments and feedback of translated centres',()=>{
 const t=structuredClone(recordTrial(bench,bench.makePreset('reference'),{},100,61))
 t.spec.model=t.spec.environment.revision='studio-si/10'
 t.spec.solver='NE-Clarabel/10'
 const rows=[...analyzeTrial(bench,t)]
 assert.ok(rows.every(f=>f.provenance.migrated&&!f.error))
 for(const f of rows)for(const side of ['l','r']){
  const b=f.simulation.motor[side],j=b.joints.upper_arm
  assert.ok(b.deficits.arm<.1&&b.deficits.wrist<.1&&j.socket.geometricGapN<.01)
  assert.equal(j.pectoral.length,3)
  assert.ok(Math.abs(Math.hypot(...j.centre.relative)-1)<1e-8)
 }
 const j=i=>rows[i].simulation.motor.l.joints.upper_arm
 assert.ok(Math.hypot(...j(1).centre.offset)>0)
 assert.ok(Math.abs(Math.hypot(...j(1).centre.offset)*1000-j(0).socket.translationMM)<1e-6)
 assert.match(detail(rows[0],'l',true),/肱骨头相对关节盂.*对肩垂直力臂/)
 assert.deepEqual(gripLever({point:[.25,2,0],forceN:[0,400,0],coupleNm:[1,0,0]},[0,0,0]),
  {forceN:400,momentNm:100,armM:.25})
})
test('specified grip observation survives inverse dynamics and contact retries',()=>{
 const t=structuredClone(recordTrial(bench,bench.makePreset('wide'),{},60,21))
 t.frames.forEach((row,i)=>row.bar.axialN=(i-10)*3)
 const rows=[...analyzeTrial(bench,t)]
 rows.forEach((f,i)=>{
  const g=f.simulation.inverse.grip
  assert.equal(g.internal.source,'provided')
  assert.ok(g.residual.balanced&&Math.abs(g.internal.axialN-t.frames[i].bar.axialN)<1e-5)
 })
 t.frames[0].bar.axialN=NaN
 assert.throws(()=>[...analyzeTrial(bench,t)],/沿杠内力/)
})
test('a shared back muscle cannot mask a shoulder deficit when the trunk hits a bound',()=>{
 const p={height:1.68,kg:80,thigh:1.1,shin:.95,torso:.93,upper:.94,lower:.93,hip:1.08,shoulder:1.05}
 const t=recordTrial(deadlift,deadlift.makePreset('low'),p,100,61,{backLimit:50,capacityMode:'size',weighting:'volume'})
 const rows=[...analyzeTrial(deadlift,t)].map(f=>f.simulation.motor)
 assert.ok(rows.some(b=>b.unmet>.1))
 for(const b of rows)for(const a of [b.l,b.r])
  assert.ok(a.deficits.arm<.1&&a.deficits.wrist<.1&&a.joints.upper_arm.socket.deficitN<.01)
})
