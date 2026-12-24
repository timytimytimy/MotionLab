import test from 'node:test'
import assert from 'node:assert/strict'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import dead from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import {sectionProblem} from '../src/simulation/vertebral.js'
import atlas from '../src/biomechanics/human/vertebral.json' with {type:'json'}

const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-5,x+' vs '+y)
for(const m of [dead,sumo])test(m.id+' · one force vector balances every cut and drives the heatmap',()=>{
 const model=m.createModel()
 for(const wasm of [false,true]){
  if(wasm)model.local.connect(()=>{},gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
  for(const lumbar of [0,24])for(const thoracic of [0,18]){
   const p={...m.makePreset('standard'),lumbar,thoracic},g=model.geometry(p,.04)
   const f=model.solve(p,.04),leg=f.simulation.recruitment.l,k=leg.pull
   near(f.metrics.l.q[0],(f.stack.pelvis+g.legs.l.tilt)*180/Math.PI)
   const {rows}=sectionProblem(g,k.air)
   const dot=v=>v.reduce((s,x,i)=>s+x*k.bundleForces[i],0)
   if(wasm)assert.equal(k.engine,'Clarabel WASM')
   near(leg.upperForces[0],dot(atlas.groups.map(i=>i===0?.5:0)))
   for(const [i,r] of rows.entries()){
    const d=k.discs[i]
    near(dot(r.arms)+d.passive+d.pressure,d.moment)
    near(dot(r.anterior)+d.gravityShear,d.shear)
    near(d.gravityCompression-dot(r.superior)+d.tension-d.lift,d.compression)
   }
   const fixed=model.solve(p,.04,{fixedCapacity:true,power:1}).simulation.recruitment.l
   assert.equal(fixed.pull.exceeded,false)
   assert.ok(fixed.pull.drive<=1.000001 && fixed.gain===1)
   near(fixed.hipMoments.reduce((a,b)=>a+b),-f.metrics.l.demand[0])
   const disc=k.discs[1]
   near(disc.muscleMoments.reduce((a,b)=>a+b),disc.active)
   assert.ok(disc.muscleMoments[5]>0 && disc.shear>0 && Math.abs(disc.shearByGroup[3])<300)
   const weak=model.solve(p,.04,{fixedCapacity:true,backLimit:30})
   assert.equal(weak.simulation.recruitment.l.pull.exceeded,true)
  }
 }
})
