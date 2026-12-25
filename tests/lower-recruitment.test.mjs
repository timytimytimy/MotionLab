import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {initSync} from '../vendor/clarabel/clarabel.mjs'
import {recruit} from '../src/simulation/wasm/recruit.js'
import {groups,bundles,problem,solveLeg,matchStrength} from '../src/families/lower-body/recruit.js'
import {surfaceLayer} from '../src/render/surface.js'
import {encode,decode} from '../src/core/motion.js'
import squat from '../src/motions/squat/index.js'
import pull from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'

initSync({module:gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))})
test('Lower-body mappings cover every path once and use existing mesh names',()=>{
 const ids=groups.flatMap(g=>g.indices)
 assert.equal(ids.length,40)
 assert.deepEqual([...ids].sort((a,b)=>a-b),bundles.map((_,i)=>i))
 const meshes=new Set(JSON.parse(readFileSync('assets/human-muscle-rig.json')).structures.map(x=>x.base))
 for(const g of groups)for(const mesh of g.meshes)assert.ok(meshes.has(mesh),mesh)
 const s=surfaceLayer()
 assert.equal(s.opacity,.5)
 for(const m of ['rectus_femoris','gluteus_maximus','gastrocnemius_medial','deltoid_anterior'])assert.ok(s.bases.has(m))
 assert.equal(surfaceLayer(['soleus']).opacity,.32)
 assert.ok(!surfaceLayer(['gluteus_maximus']).bases.has('gluteus_maximus'))
})
for(const motion of [squat,pull,sumo]){
 const model=motion.createModel()
 test(motion.id+' • compare 40 active forces against the bench Clarabel WASM optimizer',()=>{
  let peak=0
  for(const key of [motion.initial,'left'])for(const t of [0,.12,.23,.35,.5]){
   const p=motion.makePreset(key),f=model.solve(p,t)
   for(const side of ['l','r']){
    const {arms,capacity,passive,demand}=problem(f.simulation.chains[side],f.metrics,f.toe,side)
    const result=f.simulation.recruitment[side]
    const caps=capacity.map(v=>v*2.5*result.gain)
    const E=demand.map((_,i)=>arms.map((r,j)=>r[i]*caps[j]/100))
    const b=demand.map((v,i)=>(v-arms.reduce((n,r,j)=>n+r[i]*passive[j],0))/100)
    const reference=recruit({capacity:caps,E,b,R:[],bias:[]})
    assert.ok(reference.y)
    const d=result.y.reduce((sum,v,i)=>sum+Math.abs(v-reference.y[i]),0)
    const error=d/reference.y.reduce((sum,v)=>sum+v,0)
    peak=Math.max(peak,error)
    assert.ok(error<.002,String(error))
    assert.ok(result.residualNm<1e-5)
    assert.deepEqual(model.muscleAt(p,t,side).sums,result.sums)
   }
  }
  console.log(motion.id,'max relative L1 difference',peak)
 })
 test(motion.id+' • matched 100 kg across controls, fixed contact loads and no capacity clipping',()=>{
  for(let mask=0;mask<2**motion.fields.length;mask++){
   const p=Object.fromEntries(motion.fields.map((k,i)=>[k.key,k.options?k.options[(mask>>i)&1].value:mask&(1<<i)?k.max:k.min]))
   for(let i=0;i<=24;i++)for(const side of ['l','r']){
    const r=model.muscleAt(p,i/48,side,{mode:'capacity'})
    assert.ok(!r.error,r.error)
    assert.ok(r.y.every(v=>Number.isFinite(v)&&v>=0))
    assert.ok(r.x.every(x=>x>=0&&x<=1))
    assert.ok(r.residualNm<1e-5)
   }
  }
 })
 test(motion.id+' • local weakness, left/right independence, disabled solve and saved experiments',()=>{
  const p=motion.makePreset(motion.initial),t=motion.start
  const opts={power:1,limb:'l',limit:60,region:'glute'}
  const a=model.solve(p,t),b=model.solve(p,t,opts)
  assert.deepEqual(a.moments,b.moments)
  const x=a.simulation.recruitment,y=b.simulation.recruitment
  assert.deepEqual(y.r.sums,x.r.sums)
  assert.ok(y.l.sums[0]<x.l.sums[0])
  if(motion===squat)assert.ok(a.simulation.recruitment.l.limited.includes('hip_flexion'))
  else assert.deepEqual(a.simulation.recruitment.l.limited,[])
  assert.equal(model.solve(p,t,{muscles:false}).simulation.recruitment.status,'skipped')
  assert.deepEqual(decode(motion,encode(motion,p,t,{recruitment:opts})).extra,opts)
  assert.throws(()=>encode(motion,p,t,{recruitment:{...opts,power:8}}))
 })
}
test('An extreme shift increases matched capacity for both poses without changing the solved forces',()=>{
 const p={...squat.makePreset('high'),depth:105,shin:44,stance:60,toe:40,shift:-6,balance:0}
 const model=squat.createModel()
 const r=model.solve(p,.5,{mode:'capacity'}).simulation.recruitment
 const baseline=model.muscleAt(squat.makePreset('high'),.5,'l')
 const before=baseline.y.slice()
 assert.ok(r.l.gain>1)
 assert.equal(r.l.gain,r.r.gain)
 matchStrength(r.l,r.r,baseline)
 assert.equal(r.l.gain,baseline.gain)
 assert.deepEqual(baseline.y,before)
 assert.equal(model.muscleAt(p,.5,'l',{power:.8}).error,'capacity')
})
