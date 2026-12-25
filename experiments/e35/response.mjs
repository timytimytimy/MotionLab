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
 for(const control of process.env.QUICK?['free']:['locked','track','free','off']){
  const rows=[]
  for(const f of respond(a,id,p,{...o,control:control==='off'?'free':control},control!=='off',step)){
   const b=f.simulation.motor
   assert(f.simulation.inverse.closure.balanced)
   rows.push({...b.response,gap:b.unmet,grip:b.gripMargin})
   if(process.env.TRACE&&rows.length%4===1)console.log(id,[b.response.t,b.response.rise*1000,b.response.offset*1000,b.response.angle,b.unmet,b.gripMargin??0].map(x=>+x.toFixed(2)))
  }
  const end=rows.at(-1),peak=k=>rows.reduce((s,x)=>Math.abs(x[k])>Math.abs(s)?x[k]:s,0)
  console.log(id,control,rows.length,end.stop,rows.filter(r=>r.gap>.1).length,[peak('gap'),peak('angle'),peak('offset')*1000,end.angle,end.rise*1000,peak('support')].map(x=>+x.toFixed(3)))
 }
}
