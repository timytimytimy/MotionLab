import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {connectInverse} from '../src/simulation/inverse.js'
import {motor} from '../src/simulation/motor.js'
import {phase,sequence,assess,variants} from '../src/simulation/motor-cycle.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
test('capacity loss transfers load between synergists and reports overload',()=>{
 const q={arms:[[.05],[.05]],caps:[1000,1000],target:[60]}
 const a=motor(q,null,.04)
 assert.ok(Math.abs(a.forces[0]-600)<.01)
 const b=motor(q,{...a.state,fatigue:[.35,0]},.04)
 assert.ok(b.forces[1]>a.forces[1]&&b.unmet<1e-5)
 const c=motor({...q,target:[125]},null,.04)
 assert.ok(c.unmet>=25-1e-6&&c.forces.every(x=>x<=1000))
})
for(const id of ['bench','squat','deadlift','sumo-deadlift'])test(id+' causal inverse cycle',async()=>{
 const motion=(await import('../src/motions/'+id+'/index.js')).default
 const model=motion.createModel(),p=motion.makePreset(motion.initial)
 const o=id.includes('deadlift')?{kg:180,power:1.8}:{}
 const frames=[...sequence(model,id,p,o)]
 assert.equal(frames.length,101)
 assert.ok(variants(motion,p).length)
 assert.ok(Number.isFinite(assess(frames).score))
 for(const [i,f] of frames.entries()){
  assert.equal(f.t,phase(id,i/100,true))
  const {inverse:d,motor:b}=f.simulation
  assert.ok(d.grip.residual.balanced&&d.closure.balanced&&d.residual.balanced)
  assert.ok(b.activation<=1+1e-6)
  for(const s of ['l','r']){
   for(const [k,v] of Object.entries(b[s].joints)){
    v.net.forEach((x,j)=>assert.ok(Math.abs(x-v.reactionN[j]-v.muscleN[j])<1e-6))
    assert.deepEqual(v.net,d.rows[k+'_'+s].forceN)
   }
  }
  for(const c of b.spine.discs){
   assert.ok(Math.abs(c.moment-c.muscle-c.passive-c.pressure-(c.bearingNm??0)-c.error)<1e-5)
   assert.ok(Number.isFinite(c.compression+c.shear))
  }
 }
 assert.equal(frames[0].simulation.motor.fatigue,0)
 assert.ok(frames[100].simulation.motor.fatigue>0)
 if(id==='squat')assert.ok(frames[50].simulation.inverse.needs.at(-1).forceN[1]>981)
 if(id==='bench'){
  const v=i=>(frames[i+1].equipment.bar.position[1]-frames[i-1].equipment.bar.position[1])/.08
  assert.ok(v(61)>v(74)&&v(74)>0&&v(91)>v(61))
 }
 if(id.includes('deadlift'))assert.ok(frames[20].simulation.motor.spine.extra>1)
})
