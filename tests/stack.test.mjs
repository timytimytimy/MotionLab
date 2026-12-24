import test from 'node:test'
import assert from 'node:assert/strict'
import squat from '../src/motions/squat/index.js'
import dead from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import {chamberState} from '../src/simulation/stack.js'

for(const m of [squat,dead,sumo])test(m.id+' · spinal shape preserves relative grips and hips during balance',()=>{
 const model=m.createModel(),p=m.makePreset(m.initial)
 for(const t of [0,.5,1]){
  const pose=curve=>model.solve(p,t,{curve})
  const f=pose(0),g=pose(.7),a=f.joints,b=g.joints
  const shift=f.equipment.bar.position.map((v,i)=>v-g.equipment.bar.position[i])
  if(m===squat||t!==.5)assert.ok(Math.hypot(...shift)<.00001)
  else assert.ok(f.simulation.support.residual.balanced&&g.simulation.support.residual.balanced)
  const distance=name=>Math.hypot(...a[name].world.map((v,i)=>v-b[name].world[i]-shift[i]))
  assert.ok(distance('spine_03')>.001)
  for(const name of ['spine_05','thigh_l','thigh_r','hand_l','hand_r'])
   assert.ok(distance(name)<(m!==squat&&t===.5&&!name.startsWith('hand')?.01:.00001),name)
 }
})
test('brace drives and excursions follow active boundaries',()=>{
 const state=u=>chamberState(null,{coupling:{wall:u,diaphragm:u,floor:u}})
 const a=state(.2),b=state(.5)
 assert.ok(b.travel.every((v,i)=>v>a.travel[i]))
 assert.ok(Math.abs(a.pressure/b.pressure-.4)<1e-8)
 assert.ok(Math.abs(chamberState(null,{pressure:6}).pressure-6)<1e-8)
})
