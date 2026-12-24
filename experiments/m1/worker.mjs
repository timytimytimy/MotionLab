import assert from 'node:assert/strict'
import {readdirSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import {Worker} from 'node:worker_threads'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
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
  if(id==='deadlift'){
   trial.frames[30].plateN=250
   trial.frames[30].plateMeasured=true
  }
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
  for(const [i,f] of [...analyzeTrial(motion,trial)].entries()){
   const w=rows[i]
   for(const k of ['run','issues','validity','feasible','outputs','observations','personal','equipment','joints'])
    assert.deepEqual(w[k],f[k],id+' '+i+' '+k)
   for(const kind of ['physiology','tissues','motor','inverse'])for(const [k,v] of Object.entries(w.simulation[kind]??{}))
    assert.deepEqual(v,f.simulation[kind][k],id+' '+i+' '+kind+'.'+k)
  }
 }
}finally{await worker.terminate()}
