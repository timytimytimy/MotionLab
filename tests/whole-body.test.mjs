import test from 'node:test'
import assert from 'node:assert/strict'
import {contact} from '../src/simulation/contacts.js'
import {verticalSupports,equilibrium} from '../src/simulation/reactions.js'
import {pressureTarget,spineBalance} from '../src/simulation/spine.js'
import {bodyProfile} from '../src/simulation/body.js'
import {standing} from '../src/simulation/balance.js'
import squat from '../src/motions/squat/index.js'
import bench from '../src/motions/bench/index.js'
import pull from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
const near=(x,y,tol=1e-7)=>assert.ok(Math.abs(x-y)<tol,`${x} vs ${y}`)

test('P0 · coverage, execution and feasibility are independent',()=>{
 const m=squat.createModel(),p=squat.makePreset('left')
 const a=m.solve(p,.5).simulation.report
 assert.equal(a.coverage,'partial')
 assert.equal(a.execution,'solved')
 assert.equal(a.feasibility,'unknown')
 assert.equal(m.solve(p,.5,{muscles:false}).simulation.report.execution,'skipped')
 for(const motion of [pull,sumo]){
  const f=motion.createModel().solve(motion.makePreset(motion.initial),.5,{gripLimit:400})
  assert.equal(f.simulation.report.feasibility,'infeasible')
  assert.equal(f.simulation.report.coverage,'complete')
  near(f.simulation.recruitment.l.pull.gripMargin,-90.5)
 }
})
test('P1 · unilateral supports, line, point, eccentric load, lift and moment residual',()=>{
 const site=x=>({point:[x,0,0],id:String(x),weight:1})
 const load=x=>[{point:[x,1,0],forceN:[0,-100,0]}]
 near(verticalSupports(load(0),[site(0)]).contacts[0].forceN[1],100)
 near(verticalSupports(load(.5),[site(-1),site(1)]).contacts[1].forceN[1],75)
 assert.ok(verticalSupports(load(2),[site(-1),site(1)]).error)
 assert.ok(verticalSupports(load(0),[]).error)
 assert.ok(!equilibrium([...load(1),{point:[0,0,0],forceN:[0,100,0]}]).balanced)
 const off=contact({preload:550})
 assert.ok(!off.closed&&off.gap>=0)
 near(off.balance,0)
})
test('P1 · closed system, signed segment loading and immutable stance under bar disturbance',()=>{
 const m=squat.createModel(),p=squat.makePreset('high'),g=m.geometry(p,.5)
 near(bodyProfile.kg,75.337)
 const args={...g,joints:g.legs,massKg:100}
 const legacy=standing({...args,bodyScale:0}),now=standing(args)
 near(legacy.contact.weight,981)
 near(now.contact.weight,1720.05597)
 near(now.legs.l.cop.z,.025267572296237946)
 near(standing({...args,shearPrior:true,friction:0}).contact.shear,0)
 const f=m.solve(p,.5)
 near(f.metrics.l.hip,126.1,.1)
 near(f.metrics.l.knee,161.9,.1)
 assert.ok(f.simulation.support.residual.balanced)
 const original=m.supportAt(p,0)
 assert.notDeepEqual(m.supportAt(p,15),original)
 assert.deepEqual(m.supportAt(p,0),original)
})
test('P1 · bench body plus offset bar balances on the back, pelvis and feet',()=>{
 const m=bench.createModel()
 for(const left of [40,50,60])for(const t of [0,.25,.5]){
  const p={...bench.makePreset(bench.initial),offsetM:bench.makePreset(bench.initial).grip*(left-50)/10000,effort:{left,spread:10,muscle:'major',capacity:100,side:'both'}}
  const f=m.solve(p,t,{muscles:false}),b=f.simulation.support
  assert.ok(b.residual.balanced&&b.barResidual.balanced)
  assert.equal(b.contacts.length,6)
  assert.ok(b.contacts.every(c=>c.forceN[1]>=0))
  near(b.contacts.reduce((s,c)=>s+c.forceN[1],0),175.337*9.81)
 }
})
test('P2 · achievable pressure, limited wall, volume and generalized balance',()=>{
 for(const p of [0,6,12,16]){
  const a=pressureTarget(p)
  near(a.pressurePa,1000*p)
  near(a.residual,0)
  assert.ok(!a.limited)
 }
 const a=pressureTarget(16,[.2,1,1])
 assert.ok(a.limited&&a.pressurePa<16000)
 near(a.residual,0)
 near(a.active[0],960)
 const spec={offset:-5,coefficients:[10,-2],drives:[null,.5],capacity:[100,20]}
 const r=spineBalance(spec)
 near(r.residual,0)
 near(r.active[0],60)
 assert.equal(spineBalance({...spec,limit:.5}).error,'capacity')
})
test('P1 · internal contacts close on the bar without doubling ground reactions',()=>{
 for(const motion of [squat,pull,sumo]){
  const model=motion.createModel()
  for(const t of [0,.02,.04,.5]){
   const {support}=model.solve(motion.makePreset(motion.initial),t,{hand:-24.525}).simulation
   assert.ok(support.barResidual.balanced&&support.residual.balanced)
   near(support.contacts.reduce((s,c)=>s+c.forceN[1],0),175.337*9.81)
  }
 }
})
