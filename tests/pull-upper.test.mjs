import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {encode,decode} from '../src/core/motion.js'
import conv from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
const mesh=new Set(JSON.parse(readFileSync('assets/human-muscle-rig.json')).structures.map(x=>x.base))
for(const motion of [conv,sumo]){
 const model=motion.createModel(),p=motion.makePreset('standard')
 model.local.connect(()=>{},gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
 test(motion.id+' • arms, neutral grip, abdominal pressure and heatmap coverage',()=>{
  for(const g of motion.display.upper)for(const m of g.meshes)assert.ok(mesh.has(m),m)
  for(const key of motion.menu[0].ids.filter(k=>k!=='custom')){
   const p=motion.makePreset(key)
   for(const t of [0,.02,.04,.255,.5,.75,.99]){
    const frame=model.solve(p,t,{mode:'capacity'}),{l,r}=frame.simulation.recruitment
    assert.ok(Math.abs(l.pull.hand+r.pull.hand+frame.contact.plateN-981)<1e-6)
    assert.deepEqual(l.upperForces,r.upperForces)
    assert.equal(l.sums.length,56)
    assert.ok(l.upperForces.every(v=>Number.isFinite(v)&&v>=0))
    if(l.pull.hand===0)assert.ok(l.pull.wr.y.every(v=>v===0))
    assert.ok(l.pull.axial>=-1e-5)
    assert.equal(l.pull.r.engine,'Clarabel WASM')
    assert.deepEqual(l.upperForces,model.muscleAt(p,t,'l',{onlyUpper:true,mode:'capacity'}).upperForces)
   }
  }
 })
 test(motion.id+' • changed constraints, snapshot, reversible path and stale results',()=>{
  const base=model.muscleAt(p,.04,'l')
  const opts={pressure:6,gripLimit:400}
  const loose=model.muscleAt(p,.04,'l',opts)
  assert.equal(base.pull.hand,490.5)
  assert.equal(loose.pull.gripMargin,-90.5)
  assert.equal(loose.pull.gripOk,false)
  assert.ok(loose.upperForces[2]<base.upperForces[2])
  assert.equal(loose.pull.lumbar,base.pull.lumbar)
  assert.deepEqual(base.upperForces,model.muscleAt(p,.96,'l').upperForces)
  assert.ok(Math.abs(loose.pull.air.residual)<1e-10)
  const doc=encode(motion,p,.04,{recruitment:opts})
  assert.equal(decode(motion,doc).extra.gripLimit,400)
  assert.throws(()=>encode(motion,p,.04,{recruitment:{pressure:100}}))
  const weak=model.muscleAt(motion.makePreset('legacy'),.04,'l',{power:.8,backLimit:50})
  assert.equal(weak.upperError,'躯干超限')
  assert.ok(weak.pull.exceeded&&weak.pull.drive>weak.pull.backCap)
  assert.equal(model.muscleAt(motion.makePreset('legacy'),.04,'l',{power:2,fixedCapacity:true}).upperError,null)
  assert.ok(model.muscleAt(p,.04,'l',{power:.8,backLimit:50}).upperError)
  assert.equal(model.muscleAt(p,.04,'l').upperError,null)
 })
}
