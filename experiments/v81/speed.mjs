// Time the shipped browser Worker in Node. Include both postMessage copies,
// validation and reporting; exclude preset generation, rendering and startup.
import assert from 'node:assert/strict'
import {readdirSync} from 'node:fs'
import {Worker} from 'node:worker_threads'
import {recordTrial} from '../../src/simulation/trial.js'
import {workerMotion} from '../../src/simulation/contract.js'
import {demandTrace} from '../../src/simulation/demand.js'
const file=readdirSync('dist/client').find(x=>/^trial-.*\.js$/.test(x))
assert(file)
const entry=new URL('../../dist/client/'+file,import.meta.url)
const start=()=>new Worker(new URL('data:text/javascript,'+encodeURIComponent(`
 import {parentPort} from 'node:worker_threads'
 globalThis.self=globalThis
 Object.assign(self,{location:{href:'http://localhost/'},postMessage:x=>parentPort.postMessage(x)})
 await import('${entry.href}')
 parentPort.on('message',data=>self.onmessage({data}))
`)))
const w=start()
async function measure(m,trial,level,joint=true){
 const rows=[]
 const t=performance.now()
 await new Promise((resolve,reject)=>{
  const receive=({error,batch,done})=>{
   if(error){reject(Error(error));return}
   rows.push(...batch)
   if(done){w.off('message',receive);w.off('error',reject);resolve()}
  }
  w.once('error',reject);w.on('message',receive)
  w.postMessage({...workerMotion(m),trial,options:{level,joint}})
 })
 const ms=performance.now()-t
 assert.equal(rows.length,trial.frames.length)
 assert(rows.every(f=>!f.error&&f.provenance.solve.level===level))
 if(level>=2)assert(!demandTrace(m,trial,rows).incomplete)
 return [ms,rows[0].provenance.solve.reused]
}
const median=x=>x.sort((a,b)=>a-b)[Math.floor(x.length/2)]
try{
 for(const id of ['squat','bench','deadlift','sumo-deadlift','elbow-demo']){
  const m=(await import('../../src/motions/'+id+'/index.js')).default
  const p=m.makePreset(m.initial),kg=id==='elbow-demo'?5:100
  const trial=recordTrial(m,p,{},kg,61)
  const flush=recordTrial(m,p,{},kg,7)
  const times={}
  const take=async(name,level,reused,joint=true)=>{
   const [ms,hit]=await measure(m,trial,level,joint)
   assert.equal(hit,reused)
   ;(times[name]??=[]).push(ms)
  }
  await measure(m,trial,4)
  for(let n=0;n<3;n++){
   for(const level of [1,2,3,4]){
    await measure(m,flush,1)
    await take('L'+level,level,0)
    await take('hot'+level,level,level)
    if(level===3)await take('promote',4,3)
   }
  }
  console.log(id,JSON.stringify(Object.fromEntries(Object.entries(times).map(([k,a])=>[k,+median(a).toFixed(1)]))))
 }
}finally{await w.terminate()}
