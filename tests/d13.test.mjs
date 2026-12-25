import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {properties} from '../src/biomechanics/human/leg/index.js'
import {scaledLeg} from '../src/biomechanics/human/leg/scaled.js'
import {activationBounds} from '../packages/engine/motor.js'
import bounds from '../experiments/d13/activation.json' with {type:'json'}
import squat from '../src/motions/squat/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))

test('normalized activation envelope matches native OpenSim integration',()=>{
 for(const [x,t,...expected] of bounds)
  activationBounds(x,t).forEach((a,i)=>assert.ok(Math.abs(a-expected[i])<1e-9))
})
test('extended hip sampling has real variation and finite boundaries',()=>{
 const leg=angle=>{
  const q=[angle,-20,130,25],p=properties(q,true)
  scaledLeg(p,q,{h:1,hip:1,thigh:1,shin:1})
  return p
 }
 assert.deepEqual(leg(128).limited,[])
 assert.notDeepEqual(leg(128).arms,leg(120).arms)
 assert.ok(leg(156).limited.includes('hip_flexion'))
})
test('squat keeps signed upper thoracic load, balanced supports and explicit unassisted failures',()=>{
 const run=recordTrial(squat,squat.makePreset(squat.initial),{},100)
 const rows=[...analyzeTrial(squat,run)]
 assert.equal(rows.length,61)
 // V89 weights costovertebral reactions by regional stiffness.
 // Independently checked by the MuJoCo RNE + least-squares reconstruction.
 // Recover the original cut before joint rib redistribution and bearing.
 const {ledger,spine}=rows[0].simulation.motor
 const cut=spine.discs.findIndex(d=>d.name==='T3/T4'),site=spine.discs[cut].rib
 const transfer=spine.discs.slice(cut).reduce((sum,{rib:r})=>
  sum+r.deltaDown*(r.z-site.z)-r.deltaBack*(r.y-site.y),0)
 const row=ledger.find(x=>x.axis==='T3/T4')
 assert.ok(Math.abs(row.target+row.bearingNm-transfer-4.42223700)<1e-5)
 const peak=Math.max(...rows.map(f=>f.personalQ.l[0]))
 assert.ok(peak>123&&peak<124)
 for(const f of rows){
  const b=f.simulation.motor
  assert.ok(f.simulation.inverse.closure.balanced)
  assert.equal(f.issues.some(x=>x.code==='moment-gap'),b.unmet>.1)
  assert.ok(b.ledger.every(x=>Math.abs(x.target-x.preload-x.muscle-x.error)<1e-5))
  assert.deepEqual([...b.l.limited,...b.r.limited],[])
 }
})
test('genuine overload still produces a recruitment gap',()=>{
 const run=recordTrial(squat,squat.makePreset(squat.initial),{power:.5},220,9)
 assert.ok([...analyzeTrial(squat,run)].some(f=>f.simulation.motor?.unmet>.1))
})
test('measured plate force stays fixed even during unloading',()=>{
 const run=recordTrial(sumo,sumo.makePreset(sumo.initial),{},100,9)
 const last=run.frames.at(-1)
 last.plateMeasured=true
 last.plateN=600
 const inv=[...analyzeTrial(sumo,run)].at(-1).simulation.inverse
 assert.equal(inv.plate.forceN[1],600)
 assert.ok(!inv.paired?.preload)
})
