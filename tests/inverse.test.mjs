import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {inertialLoads} from '../src/simulation/wasm/inverse.js'
import {connectInverse} from '../src/simulation/inverse.js'
import bench from '../src/motions/bench/index.js'
import squat from '../src/motions/squat/index.js'
import pull from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
connectInverse(bytes)
const near=(a,b,e=1e-6)=>assert.ok(Math.abs(a-b)<e,a+' vs '+b)
test('Newton Euler · translation, angular acceleration and quaternion sign',()=>{
 const dt=.04
 const body=t=>[{name:'bar',m:100,I:[1,30,30],pos:[t*t,-t*t,2*t*t],q:[0,0,Math.sin(t*t),Math.cos(t*t)]}]
 const b=body(dt)
 b[0].q=b[0].q.map(x=>-x)
 const r=inertialLoads(body(-dt),body(0),b,dt)[0]
 ;[200,781,400].forEach((x,i)=>near(r.forceN[i],x))
 near(r.coupleNm[2],30*4) // qz=sin(t²) means angle 2t², angular acceleration 4
 assert.throws(()=>inertialLoads(b,b,b,0))
})
test('constant oblique spin requires gyroscopic torque',()=>{
 const body=t=>[{name:'bar',m:20,I:[2,5,6],pos:[0,0,0],q:[Math.sin(t/2)/Math.SQRT2,Math.sin(t/2)/Math.SQRT2,0,Math.cos(t/2)]}]
 near(inertialLoads(body(-.1),body(0),body(.1),.1)[0].coupleNm[2],1.5)
})
for(const m of [bench,squat,pull,sumo])test(m.id+' · 3D six-component residuals, support signs and seek invariance',()=>{
 const model=m.createModel(),p=m.makePreset(m.initial)
 model.local?.connect(()=>{},bytes)
 const run=t=>model.solve(p,t,{inverse:true})
 let min=Infinity,max=-Infinity
 for(let i=0;i<=100;i++){
  const f=run(i/100),d=f.simulation.inverse
  assert.ok(d.rows,m.id+' '+i+' '+d.error)
  assert.ok(d.closure.balanced&&d.residual.balanced&&d.grip.residual.balanced)
  assert.equal(d.needs.length,22)
  for(const c of d.contacts){
   const [x,y,z]=c.forceN
   assert.ok(y>=0&&Math.hypot(x,z)<=.5*y+1e-6)
  }
  for(const r of Object.values(d.rows))assert.ok(Number.isFinite(r.force+r.moment))
  const fy=d.needs.at(-1).forceN[1]
  min=Math.min(fy,min);max=Math.max(fy,max)
 }
 assert.ok(min<981&&max>981)
 const f=run(.23);run(.81)
 near(f.simulation.inverse.rows.thigh_l.moment,run(.23).simulation.inverse.rows.thigh_l.moment)
 assert.deepEqual(f.joints,model.solve(p,.23).joints)
})
test('early deadlift · compare joint axes rather than a single world component',()=>{
 const [a,b]=[pull,sumo].map(m=>m.createModel().solve(m.makePreset('standard'),.1,{inverse:true}).simulation.inverse.rows)
 assert.ok(a.thigh_l.momentNm[0]>b.thigh_l.momentNm[0])
 assert.ok(a.shin_l.extensionNm<b.shin_l.extensionNm)
})
test('eccentric bench and heavy perturbation track individual contacts',()=>{
 const p=bench.makePreset(bench.initial)
 const b=bench.createModel().solve({...p,offsetM:p.grip*.001,effort:{...p.effort,left:60,spread:10}},.33,{inverse:true,muscles:false}).simulation.inverse
 assert.ok(b.closure.balanced&&b.grip.contacts[0].forceN[1]>b.grip.contacts[1].forceN[1])
 for(const m of [pull,sumo]){
  const a=m.createModel()
  a.local.connect(()=>{},bytes)
  for(const t of [0,.14,.2,.25,.5,1]){
   const f=a.solve(m.makePreset(m.initial),t,{inverse:true,column:true,kg:180,collapse:true,power:1.8})
   const d=f.simulation.inverse
   assert.ok(d.closure.balanced)
   near(f.equipment.bar.massKg,180)
  }
 }
})
