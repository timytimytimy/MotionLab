import {gunzipSync} from 'node:zlib'
// Exercise the exact packaged Worker under Node, including asset unpacking.
import {Worker} from 'node:worker_threads'
import {readFileSync} from 'node:fs'
import {strict as assert} from 'node:assert'
import {setTimeout as wait} from 'node:timers/promises'
const path=readFileSync('dist/client/index.html','utf8').match(/squat:"(\/opensim-\w+.js)"/)[1]
const code=readFileSync('dist/client'+path,'utf8')
let posts=0,live
globalThis.motionLabSolvers={squat:path}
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
import {validateCoupling} from '../src/motions/squat/coupled-panel.js'
import squat from '../src/motions/squat/index.js'
const model=squat.createModel()
let draws=0
model.local.connect(()=>draws++,gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const get=(rack,hand=0,pressure=12)=>model.solve(squat.makePreset(rack),.5,{hand,pressure}).simulation.recruitment.l
try{
 assert.ok(get('high').hasArm)
 const deadline=Date.now()+120000
 for(const [rack,h,p,mf,mid] of [['high',0,12,750.9759,754.2569],['low',0,12,882.032,606.5485],['high',-24.525,6,790.4,478.702],['high',24.525,12,750.9759,null]]){
  let r=get(rack,h,p)
  while(r.upperPending&&Date.now()<deadline){await wait(30);r=get(rack,h,p)}
  assert.equal(r.upperSource,'OpenSim 系数 · WASM')
  assert.ok(Math.abs(r.mf-mf)<.05)
  if(mid===null)assert.equal(r.upperForces[13],null)
  else assert.ok(Math.abs(r.upperForces[13]-mid)<.05)
  console.log(rack,h,p,r.mf,r.upperForces[13])
 }
 assert.equal(posts,0);assert.equal(draws,0)
 const coupling=validateCoupling({})
 const p=squat.makePreset('high'),pitch=model.measure(p,.5).pitch
 async function result(fn){
  let r=fn()
  while(r?.pending||r?.upperPending){
   assert.ok(Date.now()<deadline)
   await wait(20);r=fn()
  }
  return r
 }
 const a=await result(()=>model.muscleAt(p,.5,'l',{coupling}))
 assert.ok(a.hasArm&&Math.abs(a.link.load.hand-4.053719)<1e-5)
 const r=await result(()=>model.local.queryState({...coupling,rack:'high',pitch,trial:true,loss:.2,index:40}))
 assert.ok(Math.abs(r.frame.barMm-19.730844)<.001&&r.arm.length===33)
 console.log('Coupled trial passed',r.frame.barMm,r.frame.pressure)
}finally{model.local.dispose()}
