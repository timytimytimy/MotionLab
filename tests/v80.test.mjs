import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {peakDemand,compareDemand} from '../packages/engine/demand.js'
import {geometry} from '../src/biomechanics/human/leg/geometry.js'
import {calibration} from '../src/biomechanics/human/strength.js'
import {fitTests,backTest} from '../src/biomechanics/human/angle-tests.js'
import {compileHuman,compileTrial,controls} from '../src/simulation/contract.js'
import {demandTrace,compareTraces} from '../src/simulation/demand.js'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import pull from '../src/motions/deadlift/index.js'
import squat from '../src/motions/squat/index.js'
import hinge from '../src/motions/elbow-demo/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const p=compileHuman({}).personal
test('peak reference point bounds include a change in peak frame',()=>{
 assert.deepEqual(peakDemand([[-80,200],[78,900]],.01),{value:80,index:0,lower:78,upper:87})
 assert.equal(compareDemand([[100,1000]],[[85,1000]],.01).direction,'uncertain')
 assert.equal(compareDemand([[100,1000]],[[75,1000]],.01).direction,'down')
 assert.throws(()=>peakDemand([],0))
 assert.throws(()=>peakDemand([[9,9]],NaN))
})
test('continuous pelvic gluteal wraps at high flexion',()=>{
 let last
 for(let q=145;q<=155;q+=.25){
  const g=geometry([q,-11.2772,78,8],p.scale)
  for(const name of ['glmax2','glmax3']){
   assert.ok(g[name].arms[0]<0)
   if(last)assert.ok(Math.abs(g[name].length-last[name].length)<.00025)
  }
  last=g
 }
})
test('synthetic multi-angle recovery and independent third angle',()=>{
 const h=calibration(p).hipMVC
 const hip=[[60,40],[100,70]].map(([x,y])=>[x,y,h.posture(x,y)(1.15)])
 const back=[[0,0],[16,6]].map(([x,y])=>[x,y,backTest(x,y,1)*.92])
 const tests={hip,back}
 const {values,reports}=fitTests(p,controls({tests}))
 assert.ok(reports.hip.rmse<.001&&reports.back.rmse<.001)
 assert.ok(Math.abs(h.posture(80,40)(h.fit(values.hipMVC))-h.posture(80,40)(1.15))<.001)
 assert.throws(()=>controls({tests,hipMVC:100}))
 assert.throws(()=>controls({tests:{hip:[[121,0,10],[90,0,20]]}}))
 assert.throws(()=>controls({tests:{back:[[0,0,10],[0,0,30]]}}))
 const t=recordTrial(squat,squat.makePreset(squat.initial),{},100,9,{tests})
 const spec=compileTrial(squat,JSON.parse(JSON.stringify(t)))
 assert.ok(Math.abs(spec.policy.hipMVC-values.hipMVC)<.001)
 assert.ok(analyzeTrial(squat,t).next().value.simulation.motor)
})
test('torque comparison survives partial recruitment and rejects incomparable pairs',()=>{
 const t=recordTrial(pull,pull.makePreset('standard'),{},100,61,{backLimit:50})
 const rows=[...analyzeTrial(pull,t)]
 const b=rows[8].simulation.motor
 assert.deepEqual(b.diagnosis.regions,{lumbar:false,caudal:false,thorax:false})
 const r=b.spine.transfer
 assert.ok(Math.abs(r.arm-.385488664)<1e-6)
 assert.ok(Math.abs(r.weight+r.support+r.inertia+r.trunk-b.spine.discs[0].moment)<1e-6)
 const x=demandTrace(pull,t,rows)
 assert.ok(x.partial&&x.extended)
 assert.ok(compareTraces(x,x,10).every(row=>row.direction==='uncertain'))
 assert.throws(()=>compareTraces(x,{...x,load:105},10))
 assert.throws(()=>compareTraces(x,{...x,incomplete:true},10))
 const copy=structuredClone(t)
 copy.spec.model=copy.spec.environment.revision='studio-si/6'
 copy.spec.solver='NE-Clarabel/6'
 assert.ok(compileTrial(pull,copy).migrated)
})
test('local hinge has only a left elbow observation',()=>{
 const t=recordTrial(hinge,hinge.makePreset(hinge.initial),{},5)
 const x=demandTrace(hinge,t,[...analyzeTrial(hinge,t)])
 assert.deepEqual(Object.keys(x.series),['l.elbow'])
})
