// Compare the actual self-contained release workers with a previous distribution.
import {Worker} from 'node:worker_threads'
import {readFileSync} from 'node:fs'
import {once} from 'node:events'
import assert from 'node:assert/strict'
import {makePreset} from '../src/motions/bench/presets.js'
import {validateCoupling} from '../src/motions/squat/coupled-panel.js'
import squat from '../src/motions/squat/index.js'

function open(dir,name){
 const html=readFileSync(dir+'/index.html','utf8')
 const path=html.match(new RegExp(name+':"(/opensim-\\w+.js)"'))[1]
 return new Worker(`
 const {parentPort}=require('node:worker_threads')
 globalThis.self=globalThis
 globalThis.WorkerGlobalScope=class{}
 globalThis.process=undefined
 self.location={href:'https://localhost/solver.js'}
 self.postMessage=data=>parentPort.postMessage(data)
 parentPort.on('message',data=>self.onmessage({data}))
 ;`+readFileSync(dir+path,'utf8'),{eval:true})
}
const p=makePreset('optimal')
p.grip=73
p.r.flare=p.l.flare=60
const pitch=squat.createModel().measure(squat.makePreset('high'),.5).pitch
const config={...validateCoupling({}),rack:'high',pitch,trial:true,loss:.2}
const receive=async w=>(await once(w,'message',{signal:AbortSignal.timeout(60000)}))[0]
for(const name of ['bench','squat']){
 const workers=[process.argv[2],process.argv[3]??'dist/client'].map(dir=>open(dir,name))
 try{
  for(const x of await Promise.all(workers.map(receive)))assert.ok(x==='ready'||x.ready,x.error??x.failure)
  const count=name==='bench'?241:161
  let solved=0
  for(let index=0;index<count;index++){
   const request=name==='bench'?{id:index,index,p,key:'trial'}:[[index,{...config,index}]]
   const [old,now]=await Promise.all(workers.map(async w=>{
    const pending=receive(w)
    w.postMessage(request)
    const reply=await pending
    delete reply.ms
    const value=name==='bench'?reply:reply[0][1]
    assert.ok(!value.error,value.error)
    return value
   }))
   assert.deepEqual(now,old,name+' '+index)
   if(now.row||now.arm)solved++
  }
  assert.ok(solved>0)
  console.log(name,count,'identical, muscle vectors',solved)
 }finally{await Promise.all(workers.map(w=>w.terminate()))}
}
