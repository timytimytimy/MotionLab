import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync} from 'node:fs'
import squat from '../src/motions/squat/index.js'
import {initialState} from '../src/motions/squat/forward/spec.js'
import {forwardClient} from '../src/motions/squat/forward/client.js'
import {run} from '../src/motions/squat/forward/run.js'

const model=squat.createModel(),p=squat.makePreset('high'),g=model.geometry(p,.5)
test('E2 rejects unsupported setups without silently changing the trial',()=>{
 assert.throws(()=>initialState({...p,shift:1},g),/对称/)
 assert.throws(()=>initialState({...p,grip:80},g),/握距/)
 assert.throws(()=>initialState(p,g,.5),RangeError)
 assert.throws(()=>run(null,null,{dt:.02}),RangeError)
})
test('a cancelled trial cannot detach the next worker',async t=>{
 const prior=globalThis.Worker,workers=[]
 t.after(()=>{if(prior)globalThis.Worker=prior;else delete globalThis.Worker})
 globalThis.Worker=class{
  constructor(){workers.push(this)}
  terminate(){this.closed=true}
  postMessage(){}
 }
 const ac=new AbortController(),client=forwardClient('test',model,ac.signal)
 const cancelled=assert.rejects(client.solve(p,.2),/已取消/)
 client.dispose()
 const next=assert.rejects(client.solve(p,.1),/加载失败/)
 await cancelled
 assert.equal(workers.length,2)
 assert.ok(workers[0].closed&&!workers[1].closed)
 workers[1].onerror()
 await next
 assert.ok(workers[1].closed)
 ac.abort()
 await assert.rejects(client.solve(p,.2))
})
test('MuJoCo perturbation, equilibrium and lower feedback ablation',{
 skip:!existsSync('node_modules/@mujoco/mujoco/mujoco.wasm')
},async()=>{
 const mj=await (await import('@mujoco/mujoco')).default()
 const seed=initialState(p,g,.2)
 const shift=rows=>rows.map(r=>1000*(r.bar[2]-rows[0].bar[2]))
 const steady=run(mj,{...seed,loss:0})
 const rows=run(mj,seed),frozen=run(mj,seed,{active:false,duration:1})
 assert.equal(rows.length,201)
 assert.ok(shift(steady).every(x=>Math.abs(x)<.01))
 assert.ok(rows.every((r,i)=>r.ms===i*20&&r.residual.balanced&&r.patches===8))
 assert.ok(Math.max(...shift(rows))>3&&Math.abs(shift(rows).at(-1))<.05)
 assert.ok(Math.max(...rows.map(r=>r.pitch-rows[0].pitch))>.005)
 assert.ok(shift(frozen)[50]>shift(rows)[50]+5)
 for(const j of [1,2,3]){
  assert.ok(rows.some(r=>Math.abs(r.feedback[j]-rows[0].feedback[j])>1))
  assert.ok(frozen.slice(6).every(r=>r.feedback[j]===frozen[6].feedback[j]))
 }
})

test('E2.2 rolling, traction limit, hand moment and independent sleeves',{
 skip:!existsSync('node_modules/@mujoco/mujoco/mujoco.wasm')
},async()=>{
 const mj=await (await import('@mujoco/mujoco')).default()
 const seed=initialState(p,g,.2)
 const experiment=support=>run(mj,{...seed,support},{duration:1})
 const dry=experiment({}),sliding=experiment({mu:.01,grip:.45})
 const peak=(rows,key)=>Math.max(...rows.map(r=>Math.abs(r.rack[key]-rows[0].rack[key])))
 assert.ok(peak(dry,'slip')<.00001&&peak(dry,'roll')>.02)
 assert.ok(peak(sliding,'slip')>.001&&sliding.some(r=>r.rack.ratio>.99))
 assert.ok(dry.some(r=>Math.abs(r.rack.plate-r.rack.shaft)>.01))
 for(const r of [...dry,...sliding]){
  const b=r.rack
  assert.ok(r.residual.balanced&&b.barResidual.balanced&&b.normal>0&&b.ratio<=1.00000001)
  assert.ok(Math.abs(b.net+r.inertia[3].coupleNm[0])<1e-6)
  assert.equal(b.hands[0].point[0],-b.hands[1].point[0])
 }
 assert.throws(()=>experiment({mu:-1}),/接触条件/)
 assert.throws(()=>experiment({grip:0}),/移出上背/)
})
