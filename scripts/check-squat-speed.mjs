import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {validateCoupling} from '../src/motions/squat/coupled-panel.js'
import squat from '../src/motions/squat/index.js'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
const model=squat.createModel()
const start=performance.now()
model.local.connect(()=>{},bytes)
const first=model.solve(squat.makePreset('high'),0).simulation.recruitment.l
console.log('First frame including init (ms)',performance.now()-start)
assert.ok(first.hasArm)
for(const rack of ['high','low'])for(const coupling of [undefined,validateCoupling({})]){
 const p=squat.makePreset(rack),times=[]
 let missing=0
 for(let i=0;i<240;i++){
  const t=(i+.371)/240,pitch=model.measure(p,t).pitch
  const begin=performance.now()
  const value=model.local.read(p,pitch,12,0,coupling)
  times.push(performance.now()-begin)
  const r=model.solve(p,t,{coupling}).simulation.recruitment.l
  assert.ok(value.core&&r.mf!=null&&r.upperForces.length===28)
  assert.equal(r.sums.length,47)
  if(!r.sums.every(Number.isFinite))missing++
 }
 times.sort((a,b)=>a-b)
 assert.equal(missing,0)
 console.log(rack,!!coupling,{missing,mean:times.reduce((x,y)=>x+y)/240,p95:times[228]})
}
model.local.dispose()
