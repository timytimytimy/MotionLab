import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {gunzipSync} from 'node:zlib'
import init from '@mujoco/mujoco'
import squat from '../../src/motions/squat/index.js'
import {initialState} from '../../src/motions/squat/forward/spec.js'
import {scene} from '../../src/biomechanics/human/stance-scene.js'
import {run} from '../../src/motions/squat/forward/run.js'
import {createTrial} from '../../src/motions/squat/forward/solve.js'

const mj=await init()
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
const model=squat.createModel(),solve=createTrial(mj,bytes)
model.local.connect(()=>{},bytes)
const jobs=[],wasm=[]
const magnitude=a=>Math.max(...a.map(Math.abs))
const peak=values=>[Math.max(...values),values.indexOf(Math.max(...values))*20]
const shift=x=>x.map(v=>v-x[0])
function compare(seed,rows,active=true){
 jobs.push({seed,xml:scene(seed),duration:rows.at(-1).ms/1000,active})
 wasm.push(rows.map(r=>[r.ms/1000,...r.bar,r.pitch-seed.pitch,r.lumbar,...r.legs[0].flat(),
  ...r.contacts[0].forceN.map((v,i)=>v+r.contacts[1].forceN[i]),r.gas.pressure,...r.feedback]))
}
for(const name of ['high','low','wide']){
 const p=squat.makePreset(name)
 const seed=initialState(p,model.geometry(p,.5),.2)
 const old=[...model.free(p,.2)]
 const {frames,frozen}=solve(seed)
 const rows=frames.map(r=>r.raw)
 compare(seed,rows)
 const bar=frames.map(x=>x.bar)
 const pitch=shift(frames.map(x=>x.metrics.pitch))
 const result={name,bar:peak(bar),minBar:Math.min(...bar),pitch:peak(pitch),old:peak(old.map(x=>x.bar)),
  feedback:rows[0].feedback.slice(1).map((_,i)=>magnitude(shift(rows.map(r=>r.feedback[i+1])))),
  pressure:Math.min(...frames.map(x=>x.pressure)),oneSecond:[bar[50],frozen],
  residual:[magnitude(rows.map(x=>x.residual.errorN)),magnitude(rows.map(x=>x.residual.errorNm))]}
 assert.ok(result.feedback.every(v=>v>.1))
 assert.ok(Math.abs(bar.at(-1))<.05&&Math.abs(pitch.at(-1))<.01)
 assert.ok(frozen>Math.abs(bar[50])+5)
 const read={bar:x=>x.bar,pitch:x=>x.metrics.pitch,P:x=>x.pressure,com:x=>1000*x.com,
  F:x=>x.F,cop:x=>1000*x.z,hip:x=>x.metrics.l.hipAngle,knee:x=>x.metrics.l.kneeAngle,ankle:x=>x.metrics.l.shinAngle,
  quads:x=>x.result.sums[1],glute:x=>x.result.sums[0],back:x=>x.result.sums[19]}
 result.deltas={}
 for(const [k,get] of Object.entries(read)){
  const values=shift(frames.map(get)),ref=shift(old.map(get))
  const errors=values.map((v,i)=>Math.abs(v-ref[i]))
  result.deltas[k]=[Math.min(...values),Math.max(...values),errors.reduce((a,b)=>a+b)/errors.length,magnitude(errors)]
 }
 for(const [i,f] of frames.entries()){
  assert.equal(old[i].ms,f.ms)
  assert.equal(f.result.sums.length,47)
  assert.ok(f.result.sums.every(Number.isFinite))
  assert.ok(f.support.residual.balanced&&f.support.barResidual.balanced)
 }
 for(const loss of [0,.1]){
  const g={...seed,loss}
  const r=run(mj,g)
  compare(g,r)
  const displacement=shift(r.map(x=>x.bar[2]*1000))
  if(!loss)assert.ok(magnitude(displacement)<.01)
  else assert.ok(peak(displacement)[0]>0&&peak(displacement)[0]<result.bar[0])
 }
 for(const loss of [0,.2]){
  const g={...seed,loss}
  const r=run(mj,g,{active:false,duration:1})
  compare(g,r,false)
  if(!loss)assert.ok(Math.abs(r.at(-1).bar[2]-r[0].bar[2])<.00001)
 }
 result.sensitivity=[]
 for(const settings of [{dt:.0005},{tc:.008},{tc:.012}]){
  const r=run(mj,seed,settings)
  const delta=shift(r.map(x=>x.bar[2]*1000))
  const error=magnitude(delta.map((x,i)=>x-bar[i]))
  assert.ok(error<.25)
  result.sensitivity.push({settings,error,peak:peak(delta)[0]})
 }
 console.log(JSON.stringify(result,(_,v)=>typeof v==='number'?+v.toPrecision(6):v))
}
const py=spawnSync('python',['experiments/e2/reference.py'],{input:JSON.stringify(jobs),encoding:'utf8',maxBuffer:16*1024*1024})
assert.equal(py.status,0,py.stderr)
const native=JSON.parse(py.stdout)
const max=wasm[0][0].map(()=>0)
let frames=0
for(const [i,run] of wasm.entries()){
 assert.equal(native[i].length,run.length)
 for(const [j,row] of run.entries()){
  frames++
  for(const [k,value] of row.entries())max[k]=Math.max(max[k],Math.abs(value-native[i][j][k]))
 }
}
console.log({frames,max})
assert.ok(max.every(x=>x<1e-6))
