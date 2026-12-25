// Compare the contact projection against a direct OpenSim station load.
// A force offset reproduces the same resultant and torque about the hand.
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync as read} from 'node:fs'
import {openModel} from '../../packages/adapter-opensim/runtime.js'
import {prepared} from '../../src/motions/squat/wasm/prepared.js'
import setup from '../../src/motions/squat/wasm/setup.json' with {type:'json'}
import basis from '../../src/motions/squat/wasm/basis.json' with {type:'json'}
import spec from '../../src/motions/bench/wasm/model.json' with {type:'json'}
import {initSync} from '../../vendor/clarabel/clarabel.mjs'
const get=name=>gunzipSync(read('vendor/'+name+'.gz'))
initSync({module:get('clarabel/clarabel.wasm')})
const shoulder=await openModel({spec:{...spec,gravity:[0,0,0],bodies:[...setup.poses.high.gravity.map(x=>x.name),'hand','scapula']},
 xml:get('opensim/bench.osim').toString(),wasmBinary:get('opensim/opensim.wasm')})
const solver=prepared(basis)
let maxError=0,change=0
for(const rack of ['high','low']){
 const {q,bar,gravity}=setup.poses[rack]
 const pitch=rack==='high'?33:44,a=pitch*Math.PI/180
 const hand=[-18,-7,0],patch=[5,-8,0]
 const solve=moment=>solver.arms({rack,pitch,wrench:{hand,patch,moment}}).y
 for(const moment of [-.15,.15]){
  const shifted=[bar[0],bar[1]-moment/hand[0],bar[2]]
  const direct=shoulder.solve(q,[...gravity.map(({kg,point})=>({point,forceN:[kg*9.81*Math.sin(a),-kg*9.81*Math.cos(a),0]})),
   {forceN:hand,point:shifted},{forceN:patch,point:[bar[0],bar[1],.11]}]).y
  const cached=solve(moment),zero=solve(0)
  assert.ok(direct&&cached&&zero)
  maxError=Math.max(maxError,...cached.map((v,i)=>Math.abs(v-direct[i])))
  change=Math.max(change,...cached.map((v,i)=>Math.abs(v-zero[i])))
 }
}
console.log({maxError,change})
assert.ok(maxError<.01&&change>.1)
