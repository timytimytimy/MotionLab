import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import squat from '../../src/motions/squat/index.js'
import {liftPlan} from '../../src/families/lower-body/compensation.js'
const rows=readFileSync(0,'utf8').trim().split('\n').map(s=>JSON.parse(s))
assert.equal(rows.length,80)
const model=squat.createModel()
model.local.connect(()=>{},gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const rack of ['high','low'])for(const mode of ['core','quad']){
 const p=squat.makePreset(rack)
 const result=await liftPlan(squat,model,p,{...squat.readExtra({}),coupling:squat.display.defaultCoupling},mode)
 const reference=rows.filter(r=>r.rack===rack&&r[mode].leg&&r[mode].drive<=(mode==='core'?.5:1))
 assert.equal(result.candidates.length,reference.length)
 const score=r=>{
  const {leg,drive}=r[mode],back=drive/(mode==='core'?.5:1)
  return Math.max(back,leg.peak)**2+.08*(leg.effort+back**2)+.10*(r.ds/8)**2+.08*(r.db/2)**2
 }
 reference.sort((a,b)=>score(a)-score(b))
 const best=result.candidates[0].pose
 assert.equal(best.shin,reference[0].shin)
 assert.equal(best.balance,reference[0].balance)
 const errors=[]
 for(const c of result.candidates){
  const v=reference.find(r=>r.shin===c.pose.shin&&r.balance===c.pose.balance)[mode]
  const [,,,air,,back,quad,glute]=c.values
  assert.ok(Math.abs(air-v.air)<1e-6&&Math.abs(back-v.back)<.01)
  const leg=model.muscleAt(c.pose,.5,'l',c.settings)
  assert.ok(leg.residualNm<1e-5&&leg.engine==='Clarabel WASM'&&leg.gain===1)
  assert.deepEqual([glute,quad],leg.sums.slice(0,2))
  errors.push(v.leg.sums.reduce((n,f,i)=>n+Math.abs(leg.sums[i]-f),0)/v.leg.sums.reduce((a,b)=>a+b))
 }
 const mean=errors.reduce((a,b)=>a+b)/errors.length,max=Math.max(...errors)
 console.log(rack,mode,errors.length,mean,max,best.shin,best.balance)
 assert.ok(mean<.02&&max<.05)
}
