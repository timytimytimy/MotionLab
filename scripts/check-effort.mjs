// Run from the MotionLab repository root with Node 24, after npm ci && npm run build.
import {Worker} from 'node:worker_threads'
import {readFileSync as read} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
const load=s=>import(pathToFileURL(resolve('src/'+s+'.js')))
const bench=s=>load('motions/bench/'+s)
const {makePreset}=await bench('presets')


const path=read('dist/client/index.html','utf8').match(/bench:"(\/opensim-\w+.js)"/)[1]
const code=read('dist/client'+path,'utf8')
const worker=new Worker(`
 const {parentPort}=require('node:worker_threads')
 globalThis.self=globalThis;globalThis.WorkerGlobalScope=class{};globalThis.process=undefined
 self.location={href:'https://localhost/solver.js'}
 self.postMessage=d=>parentPort.postMessage(d)
 parentPort.on('message', data=>self.onmessage({data}))
 ;`+code,{eval:true})
import {once} from 'node:events'
const [boot]=await once(worker,'message')
if(!boot.ready)throw Error(boot.error)
import assert from 'node:assert/strict'
const rows=read('tests/fixtures/effort.csv','utf8').trim().split('\n').slice(1)
let id=0,max=0
async function evaluate(p,index){
 worker.postMessage({id:++id,p,index,steps:128,key:JSON.stringify(p)})
 const [reply]=await once(worker,'message')
 assert.equal(reply.id,id)
 assert.ok(!reply.error,reply.error)
 return reply.row
}
try{
 for(const line of rows){
   const [key,...fields]=line.split(',')
   const [index,lat,share,capacity,...expected]=fields.map(Number)
   const left=Math.round(share*100)
   const p={...makePreset(key),solverSide:'l',effort:{spread:Math.round(lat*100),left,capacity:Math.round(capacity*100),side:'l'}}
   const row=await evaluate(p,index)
   assert.ok(row,line)
   const results=[row[17]+row[18]+row[19],row[23],row[30],row[11],row[33],row[35]]
   results.forEach((v,i)=>{
     const delta=Math.abs(v-expected[i])
     max=Math.max(max,delta)
     assert.ok(delta<.05,[key,index,lat,share,capacity,i,v,expected[i]])
   })
 }
 console.log(rows.length,'native reference cases; max deviation',max)
 const p=makePreset('optimal')
 const a=await evaluate(p,197)
 const limited=await evaluate({...p,effort:{side:'l',capacity:80},solverSide:'r'},197)
 const drift=Math.max(...a.map((v,i)=>Math.abs(v-limited[i])))
 assert.ok(drift<1e-4,drift)
 console.log('Unaffected side numeric drift',drift)
}finally{await worker.terminate()}
