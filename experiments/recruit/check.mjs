import {groups} from '../../src/families/lower-body/recruit.js'
import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
import {gunzipSync} from 'node:zlib'
import {readFileSync as read} from 'node:fs'
import assert from 'node:assert/strict'
import poses from '../sections/v54.json' with {type:'json'}
const oracle=JSON.parse(read(0,'utf8'))
const peak={group:0,hip:0,moment:0,load:0,core:0,leg:0,forceResidual:0,torqueResidual:0}
const l1=(x,y)=>x.reduce((s,f,i)=>s+Math.abs(f-y[i]),0)/y.reduce((s,f)=>s+Math.abs(f),0)
for(const m of [conv,sumo]){
 const model=m.createModel()
 model.local.connect(()=>{},gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
 poses.forEach(({id,L,T},j)=>{
  if(id!==m.id)return
  const p={...m.makePreset('standard'),lumbar:L,thoracic:T},f=model.solve(p,.04)
  const a=f.simulation.recruitment.l,k=a.pull,r=oracle[j],d=k.discs[1]
  assert.equal(k.engine,'Clarabel WASM')
  assert.equal(a.engine,'Clarabel WASM')
  for(const [i,x] of k.discs.entries()){
   peak.group=Math.max(peak.group,...x.muscleMoments.map((m,k)=>Math.abs(m-r.momentsByGroup[i][k])))
   peak.moment=Math.max(peak.moment,Math.abs(r.moments[i]-x.moment))
   peak.load=Math.max(peak.load,Math.abs(x.compression-r.loads[i]),Math.abs(x.shear-r.loads[i+4]))
   peak.forceResidual=Math.max(peak.forceResidual,x.residualN)
   peak.torqueResidual=Math.max(peak.torqueResidual,x.residualNm)
  }
  for(const [i,g] of groups.entries()){
   const m=g.indices.reduce((s,k)=>s+r.hipAct[k]+r.hipPass[k],0)
   peak.hip=Math.max(peak.hip,Math.abs(a.hipMoments[i]-m))
  }
  assert.ok(!k.scaled&&!k.exceeded&&a.gain===1)
  peak.core=Math.max(peak.core,l1(k.bundleForces,r.forces))
  peak.leg=Math.max(peak.leg,l1(a.y,r.leg))
  console.log(id,L,T,[d.compression,d.shear,k.forces[0],a.sums[0]].map(Math.round),k.drive.toFixed(2),a.gain.toFixed(2))
 })
}
console.log(peak)
assert.ok(peak.group<.25&&peak.hip<2&&peak.core<.01&&peak.leg<.03&&peak.moment<.25&&peak.load<10&&peak.forceResidual<1e-5&&peak.torqueResidual<1e-5)
