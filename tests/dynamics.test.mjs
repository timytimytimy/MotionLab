import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {floorStep,inverseSagittal,rotateCluster,step} from '../src/simulation/dynamics.js'
import squat from '../src/motions/squat/index.js'
const near=(x,y,tol=1e-8)=>assert.ok(Math.abs(x-y)<tol,x+' vs '+y)
test('P5 · preload, lift, flight and impact conserve vertical impulse',()=>{
 const kg=100
 let state={height:0,speed:0}
 for(const [force,dt,closed] of [[400,.1,true],[1200,.1,false],[0,.01,false],[0,.3,true]]){
  const next=floorStep(state,kg,force,dt)
  near(kg*(next.speed-state.speed),(force-981)*dt+next.impulse+next.normalImpulse)
  assert.equal(next.closed,closed)
  assert.ok(next.height>=0&&next.impulse>=0&&next.normalImpulse>=0)
  if(dt===.3)assert.ok(next.impulse>0&&next.speed===0&&next.eventTime<dt)
  state=next
 }
 const impact=floorStep({height:.1,speed:-3},kg,1200,.1)
 assert.ok(impact.impulse>0&&impact.height>0&&impact.speed>0)
 near(kg*(impact.speed+3),21.9+impact.impulse)
})
test('P5 · inverse at identical posture includes centripetal acceleration and moment',()=>{
 const parts=[[10,.2,.4]]
 const a=inverseSagittal(rotateCluster(parts,0,0,0))
 const b=inverseSagittal(rotateCluster(parts,0,2,0))
 near(a.cop,.2);near(b.forward,-8);near(b.vertical,82.1);near(b.moment,a.moment)
 const c=inverseSagittal(rotateCluster(parts,0,2,3))
 near(c.moment-a.moment,-6)
 assert.equal(inverseSagittal([{kg:1,z:0,h:1,ay:-9.81}]).cop,null)
 assert.throws(()=>step(()=>[NaN],[0],0,.1))
})
test('P5 · static limit and loss, transient reaction reversal and convergence',()=>{
 const m=squat.createModel(),p=squat.makePreset('high')
 assert.throws(()=>m.release(p,.2))
 m.local.connect(()=>{},gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
 assert.throws(()=>m.release({...p,shift:1},.2))
 const base=m.muscleAt(p,.5,'l',{fixedCapacity:true,coupling:squat.display.defaultCoupling})
 const zero=m.release(p,0)
 for(const r of zero){
  near(r.bar,0)
  base.sums.forEach((v,j)=>near(r.sums[j],v,.001))
 }
 const a=m.release(p,.2),b=m.release(p,.2,.001)
 assert.equal(a.length,81)
 a.forEach((r,i)=>{
  near(r.pitch,b[i].pitch,.001)
  assert.equal(r.sums.length,48)
  assert.ok(!r.error&&r.sums.every(Number.isFinite))
 })
 near(a[26].bar,12.564,.01)
 assert.ok(a[8].z<a[0].z&&a[8].bar>0&&a[26].z>a[0].z)
 assert.ok(a[8].sums[19]<a[0].sums[19]&&a[26].sums[19]>a[0].sums[19])
 assert.ok(a[26].sums[1]<a[0].sums[1]&&a[26].sums[0]>a[0].sums[0])
 assert.ok(Math.abs(a.at(-1).bar)<.1)
})
