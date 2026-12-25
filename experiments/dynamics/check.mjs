import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import squat from '../../src/motions/squat/index.js'
const model=squat.createModel()
model.local.connect(()=>{},gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const trials=readFileSync(0,'utf8').trim().split('\n').map(s=>JSON.parse(s))
assert.equal(trials.length,6)
for(const {rack,loss,rows} of trials){
 const p=squat.makePreset(rack),a=model.release(p,loss),b=model.release(p,loss,.001)
 const max=fn=>Math.max(...a.map((r,i)=>Math.abs(fn(r,rows[i],i))))
 const err=a.map((r,i)=>rows[i].sums.reduce((s,v,j)=>s+Math.abs(v-r.sums[j]),0)/rows[i].sums.reduce((x,y)=>x+y))
 const metrics=[max((r,t)=>r.pitch-t.pitch),max((r,t)=>r.bar-t.bar),max((r,t)=>r.z-t.z),max((r,t)=>r.F-t.F),max((r,t)=>r.sums[19]-t.back),max((r,t,i)=>r.pitch-b[i].pitch),Math.max(...err),err.reduce((a,b)=>a+b)/81]
 console.log(rack,loss,metrics,new Set(a.map(r=>r.error)))
 assert.equal(a.length,81)
 assert.ok(a.every(r=>!r.error&&r.sums.length===48&&r.sums.every(Number.isFinite)&&r.engine==='Clarabel WASM'&&r.residual<1e-5))
 assert.ok(metrics.every((v,i)=>v<[.01,.1,.0001,.2,1,.001,.05,.02][i]))
}
const arms=readFileSync(process.argv[2],'utf8').trim().split('\n').map(s=>JSON.parse(s))
assert.equal(arms.length,12)
let worst=0
for(const rack of ['high','low']){
 const rows=model.release(squat.makePreset(rack),.2)
 for(const [key,i,sums] of arms)if(key===rack)
  worst=Math.max(worst,...sums.map((v,j)=>Math.abs(v-rows[i].sums[24+j])))
}
console.log('shoulder max N',worst)
assert.ok(worst<.05)
