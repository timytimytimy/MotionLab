import assert from 'node:assert/strict'
import {readdirSync} from 'node:fs'
import {recordTrial} from '../../src/simulation/trial.js'
import {Worker} from 'node:worker_threads'
const file=readdirSync('dist/client').find(x=>/^trial-.*\.js$/.test(x))
assert.ok(file,'run npm run build:full first')
const url=new URL('../../dist/client/'+file,import.meta.url)
const worker=new Worker(new URL('data:text/javascript,'+encodeURIComponent(`
 import {parentPort} from 'node:worker_threads'
 globalThis.self=globalThis;Object.assign(self,{location:{href:'http://localhost/'},postMessage:x=>parentPort.postMessage(x)})
 await import('${url.href}')
 parentPort.on('message',data=>self.onmessage({data}))
`)))
try{
 for(const id of ['elbow-demo','bench','squat','deadlift','sumo-deadlift']){
  const motion=(await import('../../src/motions/'+id+'/index.js')).default
  const trial=recordTrial(motion,motion.makePreset(motion.initial),{lower:1.04},id==='elbow-demo'?5:100)
  const rows=[]
  const start=performance.now()
  await new Promise((resolve,reject)=>{
   worker.once('error',reject)
   const receive=({error,batch,done})=>{
    if(error){reject(Error(error));return}
    rows.push(...batch)
    if(done){worker.off('message',receive);resolve()}
   }
   worker.on('message',receive)
   worker.postMessage({motionId:id,trial})
  })
  console.log(id,rows.length,rows.filter(f=>f.error).length,Math.round(performance.now()-start),'ms')
  assert.equal(rows.length,61)
  assert.ok(rows.every(f=>Number.isFinite(f.simulation.motor?.l.joints.forearm.total)))
 }
}finally{await worker.terminate()}
