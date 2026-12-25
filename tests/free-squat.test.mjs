import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import squat from '../src/motions/squat/index.js'
import {chainState} from '../src/simulation/planar-chain.js'
import {chartPaths} from '../src/presentation/chart.js'

const near=(x,y,tol=1e-8)=>assert.ok(Math.abs(x-y)<tol,x+' vs '+y)
test('free chain · leaning forward increases gravity torque at a vertical pivot',()=>{
 const state=chainState([[2,[0,1]]],[.1],[0],2)
 near(state.solve([0])[0],9.81*Math.sin(.1))
 near(state.com,Math.sin(.1))
 assert.throws(()=>chainState([[2,[0,0]]],[0],[0],2).solve([0]))
})
test('replay chart may use local force range without changing normal plots',()=>{
 const a=[8450,8400,8500],b=[8450,8450,8450]
 assert.equal(chartPaths(a,b).bottom,0)
 const c=chartPaths(a,b,true)
 assert.ok(c.bottom>8000&&c.top>=8500&&c.bottom<=8400)
})
test('three-joint replay · dynamic loads, skeleton, grip and feet share the same samples',()=>{
 const model=squat.createModel()
 const p=squat.makePreset('high')
 assert.throws(()=>[...model.free(p,.2)])
 model.local.connect(()=>{},gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
 assert.throws(()=>[...model.free({...p,shift:1},.2)])
 assert.throws(()=>[...model.free({...p,grip:70},.2)])
 const a=[...model.free(p,.2)]
 const initial=model.solve(p,.5,{fixedCapacity:true,coupling:squat.display.defaultCoupling})
 const dist=(x,y)=>Math.hypot(...x.map((v,i)=>v-y[i]))
 const grip=f=>dist(f.joints.hand_l.world,f.equipment.bar.position)
 initial.simulation.recruitment.l.sums.forEach((v,i)=>near(v,a[0].result.sums[i],.001))
 assert.equal(a.length,201)
 for(const [i,dynamic] of a.entries()){
  const f=model.solve(p,i/200,{dynamic})
  assert.equal(f.simulation.report.coverage,'complete')
  assert.ok(f.simulation.support.residual.balanced&&f.simulation.support.barResidual.balanced)
  assert.ok(f.simulation.support.contacts.every(c=>c.marginN>0))
  near(f.simulation.seconds,dynamic.ms/1000)
  near(grip(f),grip(initial))
  near(f.equipment.bar.position[2],.04+dynamic.bar/1000)
  for(const s of ['l','r']){
   assert.equal(f.simulation.recruitment[s].sums,dynamic.result.sums)
   for(const [name,joint] of [['foot','ankle'],['shin','knee'],['thigh','hip']]){
    near(dist(f.joints[name+'_'+s].world,f.support[s].points[joint]),0)
   }
   near(dist(f.joints['foot_'+s].world,initial.joints['foot_'+s].world),0)
  }
 }
 for(const axis of ['hipAngle','kneeAngle','shinAngle']){
  assert.ok(Math.max(...a.map(r=>Math.abs(r.metrics.l[axis]-a[0].metrics.l[axis])))>.1)
 }
 near(a[35].bar,5.574,.001)
 assert.ok(Math.abs(a.at(-1).bar)<.1)
 assert.ok(a[35].result.sums[1]<a[0].result.sums[1])
 assert.ok(a[12].result.sums[19]<a[0].result.sums[19])
 assert.ok(a[12].result.sums.slice(24).some((v,i)=>Math.abs(v-a[0].result.sums[i+24])>.01))
})
