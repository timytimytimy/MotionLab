// Exercise the exact packaged Worker under Node, including asset unpacking.
import {Worker} from 'node:worker_threads'
import {readFileSync} from 'node:fs'
import {strict as assert} from 'node:assert'
import {makePreset} from '../src/motions/bench/presets.js'
import {benchSource} from '../src/motions/bench/clip-source.js'
import {setTimeout as wait} from 'node:timers/promises'
const path=readFileSync('dist/client/index.html','utf8').match(/bench:"(\/opensim-\w+.js)"/)[1]
const code=readFileSync('dist/client'+path,'utf8')
let posts=0,live
globalThis.motionLabSolvers={bench:path}
globalThis.Worker=class {
  constructor(url){
    assert.equal(url,path)
    live=this.thread=new Worker(`
     const {parentPort}=require('node:worker_threads')
     globalThis.self=globalThis;globalThis.WorkerGlobalScope=class{};globalThis.process=undefined
     self.location={href:'https://localhost/solver.js'}
     self.postMessage=d=>parentPort.postMessage(d)
     parentPort.on('message', data=>self.onmessage({data}))
     ;`+code,{eval:true})
    this.thread.on('message',data=>{if(data.error)console.log(data.error,this.last);this.onmessage({data})})
    this.thread.on('error',e=>{console.error(e.message);this.onerror(e)})
  }
  postMessage(d){posts++;this.last={index:d.index,knot:d.knot,key:d.key};this.thread.postMessage(d)}
  terminate(){this.thread.terminate()}
}
globalThis.fetch=async()=>{throw Error('Unexpected network request')}
const ac=new AbortController()
let playing=false
const provider=benchSource({signal:ac.signal,draw(){},playing:()=>playing})
const p=makePreset('optimal')
p.grip=73;p.r.flare=p.l.flare=60
const at=(p,i,role)=>provider.read(p,{t:i/240},100,2,-5,2.5,role)
async function until(fn){
  for(let n=0;n<1500;n++){
    const r=fn()
    if(r)return r
    await wait(20)
  }
  throw Error('Timeout: '+posts)
}
try{
 const frame=await until(()=>{const r=at(p,188);return r.values&&!r.interpolated&&r})
 assert.equal(frame.source,'opensim-wasm')
 assert.ok(Math.abs(frame.values[23]-157.8)<.06)
 console.log('73 cm, 60°',frame.values[23],frame.solveMs)
 playing=true
 let i=0
 const curve=await until(()=>{const r=at(p,i++%241);return r.values&&!r.refining&&r})
 console.log('clip',curve.samples,'knots,',posts,'calls')
 const calls=posts
 const rows=Array.from({length:241},(_,j)=>at(p,j))
 assert.ok(rows.every(r=>r.values?.length===33&&r.values.every(Number.isFinite)))
 assert.equal(posts,calls)
 assert.ok(rows[0].values.every((v,k)=>Math.abs(v-rows[240].values[k])<1e-7))
 playing=false
 const locked=await until(()=>{const r=at(p,240);return r.values&&!r.interpolated&&r})
 assert.ok(Math.abs(locked.values[23]-120.5)<.06)
 const narrow=makePreset('narrow')
 await until(()=>at(narrow,120).unreachable)
 console.log('Lockout, cache, non-reachable verified')
 if(process.argv[2]){
   const ref=JSON.parse(readFileSync(process.argv[2],'utf8'))
   const byName=k=>k==='73cm-60deg'?p:k==='no-retraction'?(()=>{const q=makePreset('optimal');q.l.travel=q.r.travel=q.l.retract=q.r.retract=0;return q})():makePreset(k)
   let max=0
   for(const expected of ref.valid){
     const q=byName(expected.case); if(expected.index===120)console.log('Checking',expected.case)
     const r=await until(()=>{const z=at(q,expected.index);return z.source==='opensim-wasm'&&!z.interpolated&&z})
     max=Math.max(max,...r.values.map((v,k)=>Math.abs(v-expected.activeN[k])))
   }
   for(const [name,index] of ref.rejected)await until(()=>at(byName(name),index).unreachable)
   console.log(ref.valid.length,ref.rejected.length,'max deviation',max)
   assert.ok(max<.1)
 }
}finally{ac.abort();await live?.terminate()}
