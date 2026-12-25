import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {compileHuman} from '../src/simulation/contract.js'
import {capsuleTension,resolveCapsule} from '../src/biomechanics/human/capsule.js'
import {socket} from '../src/biomechanics/human/socket.js'
import {ribCompliance,ribBridge} from '../src/biomechanics/human/section-load.js'
import {geometry} from '../src/biomechanics/human/leg/geometry.js'
import {detail} from '../src/presentation/physiology-panel.js'
import {gripUse} from '../src/biomechanics/human/distribute.js'
import bench from '../src/motions/bench/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const near=(x,y,t=1e-6)=>assert.ok(Math.abs(x-y)<t,x+' vs '+y)
test('passive transverse support is bounded, signed, and conserves shear',()=>{
 const g=socket({scapula_l:{orientation:[0,0,0,1]}},'l',1)
 for(const axial of [-40,0,400,2000])for(const x of [-1200,-40,0,40,1200]){
  const h=resolveCapsule(g,axial,x,30)
  near(h.bedN+h.labrumN+h.capsuleN+h.unbalancedShearN,Math.hypot(x,30))
  assert.ok(h.translationMM<=1.7&&h.deficitN>=-axial)
  if(h.unbalancedShearN>0)near(h.translationMM,1.7)
 }
 near(capsuleTension(0,1),0)
 near(capsuleTension(1.7,1)*4,capsuleTension(3.4,2))
 const f=resolveCapsule(g,500,-120,0),b=resolveCapsule(g,500,120,0)
 assert.notEqual(f.labrumN,b.labrumN)
})
test('regional thorax stiffness changes force distribution while preserving moment',()=>{
 const cuts=Array.from({length:17},(_,j)=>[j*.003,j*.022])
 const rows=t=>ribBridge(cuts,[.03,.22],625,50,45,t)
 const a=rows(0),b=rows(12)
 near(ribCompliance(16,0).stiffness,3.15)
 near(ribCompliance(10,0).stiffness,13.08)
 near(ribCompliance(6,0).stiffness,7.16)
 assert.notEqual(a[12].local.down,b[12].local.down)
 for(const r of [a,b]){
  near(r[5].force,625);near(r[5].shear,50);near(r[5].couple,45)
 }
})
test('deep posterior routes agree with OpenSim station and tangent audit',()=>{
 const scale=compileHuman({}).personal.scale
 for(const x of [120,130,140,150,155]){
  const g=geometry([x,0,90,0],scale)
  for(const id of ['semimem','semiten','bflh','addmagIsch']){
   assert.ok(g[id].settled&&g[id].arms[0]<0)
  }
  if(x===150){
   near(g.bflh.length,.517255251,.0003)
   near(-g.bflh.arms[0],.050482291,.0005)
  }
 }
})
test('V88 replay, bounded hands, conditional strength curve and component UI',()=>{
 const t=structuredClone(recordTrial(bench,bench.makePreset('wide'),{},100,61))
 t.spec.model=t.spec.environment.revision='studio-si/9'
 t.spec.solver='NE-Clarabel/9'
 const rows=[...analyzeTrial(bench,t)]
 assert.ok(rows.every(f=>f.provenance.migrated&&!f.error))
 const f=rows.find(f=>f.simulation.inverse.redistributed==='hands')
 assert.ok(f)
 for(const sample of rows){
  assert.ok(sample.simulation.inverse.grip.residual.balanced)
  for(const c of sample.simulation.inverse.grip.contacts)if(c.id.startsWith('hand-'))
   assert.ok(gripUse(c).force<=sample.personal.profile.gripN+.00001)
  assert.ok(sample.outputs.shoulder!=='unsupported')
 }
 const c=f.simulation.motor.hipCurve.l
 near(Object.values(c.contribution).reduce((a,b)=>a+b),c.maxNm)
 for(const section of ['盂唇','伸髋上界','胸廓分区'])assert.ok(detail(f,'l',true).includes(section))
})
test('a contact couple produced by opposite edges is not shaft twist',()=>{
 const c={forceN:[0,500,0],coupleNm:[2,0,12],patches:[
  {point:[-.04,0,0],forceN:[0,100,0]},{point:[.04,0,0],forceN:[0,400,0]}]}
 assert.deepEqual(gripUse(c),{force:500,twist:2})
})
