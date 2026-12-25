import {connectInverse} from '../../src/simulation/inverse.js'
import {respond} from '../../src/simulation/response.js'
import {step} from '../../src/simulation/motor-cycle.js'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import assert from 'node:assert/strict'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const id of ['squat','deadlift','sumo-deadlift','bench']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default,a=m.createModel(),p=m.makePreset(m.initial)
 const o=id.includes('deadlift')?{kg:180,power:1.8,gripLimit:1000}:{}
 function trial(options){
  const frames=[]
  for(const f of respond(a,id,p,{...o,control:'free',...options},true,step)){
   const b=f.simulation.motor
   const d=f.simulation.inverse
   assert(d.closure.balanced&&d.grip.residual.balanced)
   if(id==='bench'){
    const [l,r]=d.grip.contacts
    const v=l.point.map((x,i)=>x-r.point[i])
    assert(Math.abs(Math.hypot(...v)-p.grip/100)<1e-8)
    assert(Math.abs(Math.atan2(v[1],v[0])-b.response.angle*Math.PI/180)<1e-7)
   }
   frames.push(b.response)
  }
  return frames
 }
 const base=trial({}),half=trial({sampleDt:.01}),off=trial({drop:0})
 const compare=(x,k,n=1,sign=1)=>Math.max(...base.map((r,i)=>Math.abs(r[k]-sign*x[i*n][k])))
 assert.equal(base.length,101);assert.equal(half.length,201)
 for(const k of ['rise','offset','angle']){
  for(let i=0;i<13;i++)assert.equal(base[i][k],off[i][k])
 }
 console.log(id,'step',compare(half,'angle',2),1000*compare(half,'rise',2),'event Δ',compare(off,'angle'),1000*compare(off,'offset'),'mm')
 if(id==='bench'){
  const right=trial({weakSide:'r'})
  const mirror=compare(right,'angle',1,-1)
  console.log('mirror',mirror,1000*compare(right,'rise'))
  assert(mirror<.05)
 }
 const strong=trial({drop:80})
 console.log(id,'80%',strong.length,strong.at(-1).stop)
}
