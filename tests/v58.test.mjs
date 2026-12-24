import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {discSection,girdle,inertialWrench} from '../src/simulation/section-load.js'
import {solveColumn} from '../src/simulation/column.js'
import pull from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import bench from '../src/motions/bench/index.js'
import squat from '../src/motions/squat/index.js'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-6,a+' vs '+b)
test('accelerating forward subtracts moment, braking adds it',()=>{
 for(const sign of [1,-1]){
  const w=inertialWrench([0,0],[{m:10,prev:[0,1],now:[0,1],next:[sign*.01,1]}],.1)
  near(w.moment,-10*sign)
 }
})
test('disc force closure, moment reversal and nonnegative nucleus',()=>{
 for(const n of [-100,0,200,12000,30000])for(const m of [0,.5,5,25]){
  const a=discSection(1,n,m),b=discSection(1,n,-m)
  near(a.front,b.rear);near((a.front+a.rear)/2,n/a.area)
  assert.ok(a.nucleus>=0&&a.error<1e-6)
 }
})
test('thorax transfers the original resultant and couple',()=>{
 for(const f of [0,2000])for(const m of [-270,0,270]){
  const a=girdle(Array.from({length:17},(_,i)=>[.02*i,.035*i]),[.27,.52],f,m)
  near(a[0].force,f);near(a[0].couple,m)
 }
})
for(const m of [bench,squat,pull,sumo])test(m.id+' full-body cuts reassemble to the external wrench',()=>{
 const a=m.createModel(),p=m.makePreset(m.initial)
 for(let i=0;i<=100;i++){
  const f=a.solve(p,i/100)
  const path=f.simulation.loadPath
  assert.ok(path?.residual?.balanced,JSON.stringify([i,path?.unavailable,path?.residual]))
  assert.equal(Object.keys(path.rows).length,22)
  for(const row of Object.values(path.rows))assert.ok(Number.isFinite(row.moment+row.force))
 }
})
for(const m of [pull,sumo])test(m.id+' capacity, perturbation and lockout counterexamples',()=>{
 const a=m.createModel(),p=m.makePreset('standard')
 a.local.connect(()=>{},bytes)
 const o={column:true,kg:180,collapse:true,power:1.8,gripLimit:1000}
 const k=t=>a.solve(p,t,o).simulation.recruitment.l.pull
 const end=k(.5),start=k(.12),drop=k(.14)
 assert.ok(end.all[1].gravityMoment<start.all[1].gravityMoment)
 assert.ok(drop.event.wall>drop.air.wall)
 assert.ok(end.minPower<end.backCap&&!end.scaled)
 const g=a.resolve(p,.5,o)
 assert.ok(g.bar.z-g.hip.z<.12)
 for(const spread of [.085,.105,.125]){
  const q=solveColumn({...g,spread},12,a.local,.4,false)
  assert.ok(q.exceeded&&!q.unbalanced&&q.minPower>.4&&q.drive>=q.minPower-1e-5)
 }
})
