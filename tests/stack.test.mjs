import test from 'node:test'
import assert from 'node:assert/strict'
import squat from '../src/motions/squat/index.js'
import dead from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import {chamberState} from '../src/simulation/stack.js'

for(const m of [squat,dead,sumo])test(m.id+' · spinal shape preserves grips and hips',()=>{
 const model=m.createModel(),p=m.makePreset(m.initial)
 for(const t of [0,.5,1]){
  const pose=curve=>model.solve(p,t,{curve}).joints
  const a=pose(0),b=pose(.7)
  const distance=name=>Math.hypot(...a[name].world.map((v,i)=>v-b[name].world[i]))
  assert.ok(distance('spine_03')>.001)
  for(const name of ['spine_05','thigh_l','thigh_r','hand_l','hand_r'])
   assert.ok(distance(name)<.00001,name)
 }
})
test('brace drives and excursions follow active boundaries',()=>{
 const state=u=>chamberState(null,{coupling:{wall:u,diaphragm:u,floor:u}})
 const a=state(.2),b=state(.5)
 assert.ok(b.travel.every((v,i)=>v>a.travel[i]))
 assert.ok(Math.abs(a.pressure/b.pressure-.4)<1e-8)
 assert.ok(Math.abs(chamberState(null,{pressure:6}).pressure-6)<1e-8)
})
