import test from 'node:test'
import assert from 'node:assert/strict'
import cases from './fixtures/c8-bench.json' with {type:'json'}
import {benchSource} from '../src/motions/bench/clip-source.js'
import {comparable} from '../src/motions/bench/comparison.js'
import {makePreset} from '../src/motions/bench/presets.js'
import {depth} from '../src/motions/bench/solver.js'
const source=benchSource({})
const read=(p,t)=>source.read(p,{t,k:depth(t),r:{retract:p.r.retract-p.r.travel*(1-depth(t))}},100,2,-5,2.5)
test('C8.1 · 14 plans, 1498 frames, direction vs independent frame solves',()=>{
 let compared=0,invalid=0
 const base=cases[0]
 for(const {name,p,rows} of cases){
  rows.forEach((row,i)=>{
   const t=(i?134+i:120)/240
   const result=read(p,t),ref=read(base.p,t)
   if(!row){assert.ok(result.unreachable);invalid++;return}
   assert.ok(comparable(result,ref),name)
   function values({sums:a}){return [a[0]+a[1],a[2],a[3],a[6],a[7]]}
   const x=values(result),b=values(ref)
   row.forEach((n,j)=>{
    const d=n-base.rows[i][j]
    if(Math.abs(d)>5){
     assert.ok((x[j]-b[j])*d>0,[name,i,j])
     compared++
    }
   })
  })
 }
 assert.deepEqual([compared,invalid],[4792,48])
})
test('C8.1 · never assign trend to an unverified fallback or a provisional curve',()=>{
 const p=makePreset('optimal');p.grip=73
 const result=read(p,.82)
 assert.ok(result.values&&result.unverified)
 for(const r of [result,{refining:true,interpolated:true},{preparing:true},{error:'x'}]){
  assert.equal(comparable(r,{}),false)
  assert.equal(comparable({},r),false)
 }
 assert.equal(comparable({refining:true,interpolated:false},{}),true)
})

import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import init from '../vendor/clarabel/clarabel.mjs'
import {recruit} from '../src/simulation/wasm/recruit.js'
import {twoSupports,muscleScales} from '../src/simulation/contacts.js'
import {handLoad,readEffort,demandFor,groups} from '../src/motions/bench/effort.js'
import {createModel} from '../src/motions/bench/model.js'
import {validate,version} from '../src/motions/bench/solver.js'
import {estimate} from '../src/motions/bench/comparison.js'
import {sampleCycle} from '../src/motions/bench/moments.js'

const near=(x,y,e=1e-8)=>assert.ok(Math.abs(x-y)<e,[x,y])
test('C8.2 · two muscles, one equality, no cone, no helper actuator',async()=>{
 await init({module_or_path:gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))})
 const solve=capacity=>recruit({capacity,E:[capacity],b:[10],R:[],bias:[]})
 const full=solve([10,20]),limited=solve([10,10])
 near(full.y[0],2,1e-5);near(full.y[1],8,1e-5)
 near(limited.y[0],5,1e-5);near(limited.y[1],5,1e-5)
 assert.equal(solve([1,1]).y,undefined)
})
test('C8.3 · static closure, sign, centre and compression',()=>{
 const p=makePreset('optimal')
 for(const spread of [-20,0,20])for(const left of [40,50,55,60]){
  p.effort=readEffort({spread,left})
  p.offsetM=(left-50)*p.grip/10000
  const [x,y]=handLoad(p,100,'l'),[u,v]=handLoad(p,100,'r')
  near(y+v,-981);near(x+u,0);near((y-v)*p.grip/200,-981*(left-50)*p.grip/10000)
  near(y,-981*left/100);near(x,-490.5*spread/100)
  for(const s of ['l','r'])near(demandFor(p,s).forceN[2],x)
 }
 assert.throws(()=>twoSupports({spanM:.7,weightN:100,centerM:.4}))
})
test('C8.3 · frame, comparison and peak samples agree for both sides',()=>{
 const model=createModel(),p=makePreset('optimal')
 const base=model.solve(p,.8,{muscles:false})
 p.effort=readEffort({left:55})
 p.offsetM=5*p.grip/10000
 const tilted=model.solve(p,.8,{muscles:false})
 for(const s of ['l','r'])for(const k of ['S','E','W'])
  near(tilted.moments[s][k],base.moments[s][k]*(s==='l'?1.1:.9))
 p.effort.spread=15
 const frame=model.solve(p,.8,{muscles:false}),peaks=sampleCycle(model.geometry,p)
 for(const side of ['l','r']){
  const {torque}=estimate(p,.8,{model,side,kg:100,supported:false})
  for(const k of ['S','E','W']){
   near(frame.moments[side][k],torque[k])
   near(frame.moments[side][k],100*peaks[side][k].values[320])
  }
 }
})
test('C8.4 · isolate limits by side and bundle, never substitute baseline',()=>{
 const p=makePreset('optimal')
 for(const [muscle,[,names]] of Object.entries(groups)){
  p.effort=readEffort({muscle,capacity:80,side:'l'})
  assert.deepEqual(validate({version,parameters:p}).effort,p.effort)
  const l=demandFor(p,'l'),r=demandFor(p,'r')
  assert.equal(l.scales.filter(s=>s===2).length,names.length)
  assert.ok(r.scales.every(s=>s===2.5))
  assert.ok(read(p,.82).error)
 }
 assert.throws(()=>muscleScales(['a'],1,['b'],.5))
 for(const e of [{left:61},{capacity:39},{side:'x'},{spread:21},{muscle:'valueOf'}])
  assert.throws(()=>validate({version,parameters:{...p,effort:e}}))
})
