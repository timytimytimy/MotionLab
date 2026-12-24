// Exercise the exact static release worker, with all network access disabled.
import {readFileSync as read} from 'node:fs'
import assert from 'node:assert/strict'
import {Worker} from 'node:worker_threads'
import {once} from 'node:events'
import squat from '../src/motions/squat/index.js'
import {initialState} from '../src/motions/squat/forward/spec.js'
import {poseOf} from '../src/motions/squat/forward/frames.js'
import {gunzipSync} from 'node:zlib'
const url=process.argv[2]??read('dist/client/index.html','utf8').match(/mujoco:"(\/mujoco-\w+.js)"/)[1]
const code=read('dist/client'+url,'utf8')
const worker=new Worker(`
 const {parentPort}=require('node:worker_threads')
 globalThis.self=globalThis
 globalThis.process=undefined
 globalThis.WorkerGlobalScope=class{}
 globalThis.fetch=async()=>{throw Error('unexpected network')}
 self.location={href:'https://localhost/worker.js'}
 self.postMessage=d=>parentPort.postMessage(d)
 parentPort.on('message',data=>self.onmessage({data}))
 ;`+code,{eval:true})
try{
 const model=squat.createModel()
 model.local.connect(()=>{},gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
 for(const name of ['high','low','wide']){
  const p=squat.makePreset(name)
  const g=initialState(p,model.geometry(p,.5),.2)
  const start=performance.now()
  worker.postMessage(g)
  const [result]=await once(worker,'message',{signal:AbortSignal.timeout(60000)})
  if(result.error)throw Error(result.error)
  const {frames,reference,physics,muscles}=result
  console.log(name,'ms',performance.now()-start,physics,muscles)
  const baseline=[...model.free(p,.2)]
  assert.equal(frames.length,201)
  assert.ok(result.frozen>frames[50].bar+5)
  assert.equal(reference.length,frames.length)
  for(const [i,row] of frames.entries()){
   assert.equal(reference[i].bar,baseline[i].bar)
   assert.equal(row.ms,i*20)
   assert.ok(row.support.residual.balanced&&row.support.barResidual.balanced)
   row.pose=poseOf(g,row.raw)
   const frame=model.solve(p,i/200,{dynamic:row})
   assert.equal(frame.simulation.report.coverage,'complete')
   assert.equal(frame.simulation.recruitment.method,'mujoco-forward')
   assert.equal(frame.simulation.recruitment.l.sums.length,47)
   assert.equal(frame.equipment.bar.position[2],row.raw.bar[2])
   for(const side of ['l','r'])for(const [key,id] of [['hip','thigh'],['knee','shin'],['ankle','foot']]){
    const actual=frame.joints[id+'_'+side].world
    const point=frame.support[side].points[key]
    assert.ok(Math.hypot(...actual.map((x,k)=>x-point[k]))<1e-6)
   }
  }
  assert.ok(frames.some(f=>f.bar>3))
 }
}finally{await worker.terminate()}
