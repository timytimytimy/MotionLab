import {readFileSync as read} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import init from '@mujoco/mujoco'
import squat from '../../src/motions/squat/index.js'
import {initialState} from '../../src/motions/squat/forward/spec.js'
import {run} from '../../src/motions/squat/forward/run.js'
import {scene} from '../../src/biomechanics/human/stance-scene.js'
import {createTrial} from '../../src/motions/squat/forward/solve.js'
import {cases} from './cases.mjs'

// Hash the unmodified c0d768a trial before comparing to the new model.
const frozen={
 high:'c489c5239796a795bebfbfe75a34c1ff3fa701c5547f3bdcbc144a0396830d4e',
 low:'118dfa5e7939bba5ae175f0dfb92ea360bc2efc2b64dcc104ee89f754f90eeba',
 wide:'de26a11037c630429436ab579faefb8a60d5937d0cccc92cd40ee623d129b545'
}
const model=squat.createModel(),mj=await init()
const solve=createTrial(mj,gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
const jobs=Object.keys(frozen).map(name=>{
 const p=squat.makePreset(name),seed=initialState(p,model.geometry(p,.5),.2)
 return {name,seed,xml:scene(seed),cases}
})
const py=process.argv[2]?read(process.argv[2],'utf8'):(()=>{
 const p=spawnSync('python',['experiments/e22/reference.py'],{input:JSON.stringify(jobs),encoding:'utf8',maxBuffer:32*1024*1024})
 assert.equal(p.status,0,p.stderr)
 return p.stdout
})()
const native=JSON.parse(py),deg=180/Math.PI
const describe=f=>[f.ms,f.bar,f.metrics.pitch,f.pressure,f.F,f.metrics.l.hipAngle,f.metrics.l.kneeAngle,f.metrics.l.shinAngle,f.result.sums[1]]
const max=a=>Math.max(...a.map(Math.abs))
const delta=a=>a.map(v=>v-a[0])
const peak=a=>[Math.max(...a),20*a.indexOf(Math.max(...a))]
const independent=Array(20).fill(0)
let samples=0
for(const {name,seed} of jobs){
 const old=solve(seed).frames.map(describe)
 const hash=createHash('sha256').update(JSON.stringify(old.map(r=>r.map(x=>+x.toFixed(6))))).digest('hex')
 assert.equal(hash,frozen[name])
 const bars=[]
 for(const [i,setting] of cases.entries()){
  const {dt=.001,loss=.2,...support}=setting
  const g={...seed,support,loss}
  const ref=native.shift()
  if(support.grip===0){
   assert.ok(ref.length<201)
   assert.throws(()=>run(mj,g),/移出上背/)
   continue
  }
  const frames=i===0||i===6?solve(g).frames:null
  const data=frames?frames.map(x=>x.raw):run(mj,g,{dt})
  assert.equal(ref.length,201)
  assert.equal(data.length,ref.length)
  const mm=delta(data.map(r=>1000*r.bar[2]))
  bars.push(mm)
  const slip=max(delta(data.map(r=>1000*r.rack.slip)))
  const ratio=max(data.map(r=>r.rack.ratio))
  const roll=max(delta(data.map(r=>r.rack.roll*deg)))
  for(const [j,r] of data.entries()){
   const b=r.rack
   const rec=[r.ms/1000,1000*r.bar[2],(r.pitch-seed.pitch)*deg,1000*b.travel,b.roll*deg,1000*b.slip,1000*b.a,
    b.normal,b.tangent,b.rollingMoment,b.hn,b.ht,b.torque,r.contacts[0].forceN[1]+r.contacts[1].forceN[1],r.gas.pressure,
    b.frictionMoment,b.bearingMoment,b.net,b.forceY,b.forceZ]
   assert.equal(rec.length,ref[j].length)
   assert.ok(r.residual.balanced&&b.barResidual.balanced&&r.patches===10&&b.normal>0&&b.ratio<=1+1e-8)
   for(const [k,v] of rec.entries())independent[k]=Math.max(independent[k],Math.abs(v-ref[j][k]))
   samples++
  }
  if(!loss)assert.ok(max(mm)<.01)
  if(i===0){
   const now=frames.map(describe)
   const differences=now[0].map((_,j)=>{
    const e=now.map((row,k)=>Math.abs((row[j]-now[0][j])-(old[k][j]-old[0][j])))
    return [e.reduce((a,b)=>a+b,0)/e.length,max(e)]
   })
   assert.ok(slip<.01&&roll>.5&&max(mm)<10)
   console.log(name,'V63',peak(old.map(r=>r[1])),'contact',peak(mm),'MAE/max',JSON.stringify(differences))
   const b=data.reduce((a,r)=>Math.abs(r.rack.frictionMoment)>Math.abs(a.rack.frictionMoment)?r:a)
   console.log('moment',b.ms,...['normal','tangent','frictionMoment','rollingMoment','torque','bearingMoment','net'].map(k=>b.rack[k]))
  }
  if(i===6)assert.ok(ratio>.99&&slip>1)
  const difference=max(mm.map((x,j)=>x-bars[i===9?6:0][j]))
  if(i>=8&&i<=11)assert.ok(difference<.15)
  console.log(name,i,'bar',peak(mm),'min',Math.min(...mm),'roll',roll,'slip',slip,'ratio',ratio,'difference',difference)
 }
}
console.log({samples,independent})
assert.equal(native.length,0)
assert.ok(independent.every(x=>x<1e-5))
