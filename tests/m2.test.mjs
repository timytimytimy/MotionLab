import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {geometry} from '../src/biomechanics/human/leg/geometry.js'
import {elbowPaths,nativeElbowPaths} from '../src/biomechanics/human/leg/scaled.js'
import {gripUse} from '../src/biomechanics/human/distribute.js'
import squat from '../src/motions/squat/index.js'
import bench from '../src/motions/bench/index.js'
import pull from '../src/motions/deadlift/index.js'
import {compileHuman} from '../src/simulation/contract.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const long={height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03}
const near=(x,y,t=1e-6)=>assert.ok(Math.abs(x-y)<t,[x,y])
test('virtual work for all 40 paths, including unseen dimensions and mixed velocities',()=>{
 const s=compileHuman({height:1.84,hip:.97,thigh:1.021,shin:.984}).personal.scale
 for(const q of [[62,-18,41,12],[103,-15,93,15],[132,-21,134,30]]){
  const v=[-.57,.34,.55,-.15],h=.0002
  const at=t=>geometry(q.map((x,i)=>x+t*v[i]*180/Math.PI),s)
  const base=at(0),plus=at(h),minus=at(-h)
  assert.equal(Object.keys(base).length,40)
  for(const [k,p] of Object.entries(base)){
   assert.ok(p.settled&&!p.seam)
   near(p.arms.reduce((a,x,i)=>a+x*v[i],0),(minus[k].length-plus[k].length)/(2*h))
   for(const c of p.contacts)assert.ok(Math.hypot(...c.perN)<=2+1e-8)
  }
 }
})
test('patellar branch and posterior elbow pulley preserve extensor signs',()=>{
 const s=compileHuman(long).personal.scale
 for(let k=130;k<=140;k+=.5){
  const g=geometry([139,-18,k,26],s)
  for(const id of ['recfem','vaslat','vasint','vasmed']){
   assert.ok(g[id].arms[2]<0)
   near(Math.hypot(...g[id].cuts[1]),1)
  }
 }
 assert.ok(nativeElbowPaths(90,s)[2][1]>0)
 for(let q=1;q<=129;q++){
  const at=t=>elbowPaths(t,s)[2]
  assert.ok(at(q)[1]<0)
  for(let i=0;i<2;i++){
   const x=a=>elbowPaths(a,s)[i]
   assert.ok(x(q)[1]>0)
   near((x(q-.001)[0]-x(q+.001)[0])*90000/Math.PI,x(q)[1],1e-5)
  }
  near((at(q-1)[0]-at(q+1)[0])*90/Math.PI,at(q)[1])
 }
})
test('generated timing is explicit, V69 input retains its failures and timestamps',()=>{
 const t=recordTrial(pull,pull.makePreset('legacy'),long,100)
 assert.ok(t.timing.factor>1)
 const original=recordTrial(pull,pull.makePreset('legacy'),long,100,61,{},{retime:false})
 assert.deepEqual(t.frames.map(({seconds,...r})=>r),original.frames.map(({seconds,...r})=>r))
 const raw=structuredClone(original)
 raw.spec.model=raw.spec.environment.revision='studio-si/2'
 delete raw.spec.environment.handWidth
 raw.spec.solver='NE-Clarabel/2'
 const copy=structuredClone(raw)
 const old=[...analyzeTrial(pull,raw)]
 assert.deepEqual(raw,copy)
 assert.ok(old.every(f=>f.provenance.migrated))
 assert.equal(old.filter(f=>f.error).length,10)
 for(const f of analyzeTrial(pull,t))assert.ok(!f.error&&f.simulation.inverse.closure.balanced)
 raw.spec.environment.gravity=10
 assert.throws(()=>[...analyzeTrial(pull,raw)])
})
for(const [m,name,kind] of [[bench,'neutralScapula','hands'],[squat,'left','feet']]){
 test('redistribution preserves wrench and capacity for '+kind,()=>{
  const t=recordTrial(m,m.makePreset(name),kind==='hands'?{power:.86}:long,100)
  let n=0
  for(const f of analyzeTrial(m,t)){
   assert.ok(!f.error&&f.simulation.motor)
   if(!f.feasible)assert.ok(f.issues.some(x=>x.code==='moment-gap'))
   const d=f.simulation.inverse
   assert.ok(d.closure.balanced&&d.grip.residual.balanced&&d.residual.balanced)
   if(d.redistributed!==kind&&d.redistributed!=='both')continue
   n++
   if(kind==='feet'||d.redistributed==='both')for(const c of d.contacts){
    assert.equal(c.patches.length,2)
    const [a,b]=c.patches
    for(let j=0;j<3;j++)near(c.forceN[j],a.forceN[j]+b.forceN[j])
    for(const {forceN:[x,y,z]} of c.patches)assert.ok(Math.abs(x)+Math.abs(z)<=.5*y+1e-5)
   }
   for(const c of d.grip.contacts.filter(c=>c.id.startsWith('hand-'))){
    const u=gripUse(c)
    assert.ok(u.force<=550.00001&&u.twist<=550*.0145+1e-5)
    if(kind==='hands'||d.redistributed==='both')assert.equal(c.patches.length,2)
   }
  }
  assert.ok(n>0)
 })
}
