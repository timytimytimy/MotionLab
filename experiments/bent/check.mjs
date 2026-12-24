import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import assert from 'node:assert/strict'
const samples=[]
const ref=JSON.parse(read(0,'utf8'))
assert.equal(ref.length,40)
const errors=[0,0,0,0],names=['moment','passive','compression','shear']
let shoulder=0,limited=0
for(const m of [conv,sumo]){
 const b=m.createModel()
 b.local.connect(()=>{},gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
 const base=m.makePreset('standard')
 for(const r of ref.filter(x=>x.id===m.id)){
  const p={...base,lumbar:r.L,thoracic:r.T}
  const f=b.solve(p,.04),a=f.simulation.recruitment.l,k=a.pull
  const g=b.geometry(p,.04)
  assert.ok(Math.abs(g.pitch-r.pitch)<1e-6)
  assert.equal(k.r.engine,'Clarabel WASM')
  assert.ok(a.sums.every(Number.isFinite))
  samples.push({p,pitch:f.stack.chest,hip:g.hip.toArray(),bar:g.bar.toArray(),load:f.contact.carried,
   arm:['upper_arm_r','forearm_r','hand_r'].map(n=>f.joints[n].world),
   raw:k.r.y,leg:a.y,q:f.metrics.l.q,demand:f.metrics.l.demand})
  if(k.limitedArm||k.limitedBack)limited++
  shoulder=Math.max(shoulder,Math.hypot(...r.shoulder.map((v,i)=>v+g.hip.toArray()[i+1]-f.shoulders.l[i+1])))
  k.discs.forEach((s,i)=>names.forEach((n,j)=>errors[j]=Math.max(errors[j],Math.abs(s[n]-r.forces[i][j]))))
  if([0,24].includes(r.L)&&[0,18].includes(r.T))console.error(m.id,r.L,r.T,'glute quad ham erector',...[...a.sums.slice(0,3),k.forces[0]].map(Math.round))
 }
}
console.error({shoulder,limited,errors})
assert.equal(limited,0)
assert.ok(shoulder<.0001&&errors.every(v=>v<.05))
console.log(JSON.stringify(samples))
