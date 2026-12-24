import {gunzipSync} from 'node:zlib'
import {readFileSync as read} from 'node:fs'
import {Worker} from 'node:worker_threads'
import {once} from 'node:events'
import assert from 'node:assert/strict'
import {recordTrial} from '../../src/simulation/trial.js'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {workerMotion} from '../../src/simulation/contract.js'
connectInverse(gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')))
const url=read('dist/client/index.html','utf8').match(/mujoco:"(\/mujoco-\w+.js)"/)[1]
const worker=new Worker(`
 const {parentPort}=require('node:worker_threads')
 globalThis.self=globalThis
 globalThis.process=undefined
 globalThis.WorkerGlobalScope=class{}
 globalThis.fetch=async()=>{throw Error('unexpected network')}
 self.location={href:'https://localhost/worker.js'}
 self.postMessage=d=>parentPort.postMessage(d)
 parentPort.on('message',data=>self.onmessage({data}))
 ;`+read('dist/client'+url,'utf8'),{eval:true})
try{
 for(const id of ['squat','bench','deadlift','sumo-deadlift','elbow-demo']){
  const m=(await import('../../src/motions/'+id+'/index.js')).default
  const t=recordTrial(m,m.makePreset(m.initial),{},id==='elbow-demo'?5:100)
  const index=m.task.plateSupport?8:30
  const trial={...t,motionId:'unseen',frames:[t.frames[index]]}
  const job=once(worker,'message')
  worker.postMessage({forward:{...workerMotion({...m,id:'unseen'}),trial,index:0,loss:.6}})
  const [r]=await job
  assert.ok(!r.error,r.error)
  assert.equal(r.loss.length,16)
  assert.deepEqual(r.base.slice(0,5),r.loss.slice(0,5))
  if(r.unmet<.1)assert.ok(r.base.at(-1).max<.05&&!r.base.at(-1).released)
  if(process.argv[2])assert.deepEqual(JSON.parse(JSON.stringify(r.loss)),JSON.parse(read(process.argv[2]+'/'+id+'.json')).rows)
  console.log(id,r.unmet,r.loss.at(-1).delta)
 }
}finally{await worker.terminate()}
