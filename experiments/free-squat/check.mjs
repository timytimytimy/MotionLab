import assert from 'node:assert/strict'
import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import squat from '../../src/motions/squat/index.js'
const model=squat.createModel()
model.local.connect(()=>{},gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
const trials=read(0,'utf8').trim().split('\n').map(s=>JSON.parse(s))
const arms=read(process.argv[2],'utf8').trim().split('\n').map(s=>JSON.parse(s))
assert.equal(trials.length,6)
assert.equal(arms.length,12)
for(const {rack,loss,rows} of trials){
 const p=squat.makePreset(rack)
 const a=[...model.free(p,loss)],b=[...model.free(p,loss,.001)]
 const max=fn=>Math.max(...a.map((r,i)=>Math.abs(fn(r,rows[i],i))))
 const err=a.map((r,i)=>rows[i].sums.reduce((s,v,j)=>s+Math.abs(v-r.result.sums[j]),0)/rows[i].sums.reduce((x,y)=>x+y))
 const metrics=[max((r,t)=>r.metrics.pitch-t.pitch),max((r,t)=>r.bar-t.bar),max((r,t)=>r.z-t.z),max((r,t)=>r.F-t.F),max((r,t)=>r.result.sums[19]-t.back),max((r,t,i)=>r.metrics.pitch-b[i].metrics.pitch),Math.max(...err),err.reduce((a,b)=>a+b)/201,
 max((r,t)=>Math.max(...r.angles.map((v,i)=>Math.abs(v*180/Math.PI-t.angles[i]))))]
 console.log(rack,loss,metrics)
 assert.equal(a.length,201)
 assert.ok(a.every(r=>r.result.sums.every(Number.isFinite)&&r.result.residualNm<1e-5))
 assert.ok(metrics.every((v,i)=>v<[.01,.1,.0001,.2,1,.001,.05,.02,.01][i]))
 if(loss===.2)for(const [key,i,sums] of arms)if(key===rack)
  assert.ok(sums.every((v,j)=>Math.abs(v-a[i].result.sums[24+j])<.05))
}
