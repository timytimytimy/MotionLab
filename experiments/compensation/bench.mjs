import {Worker} from 'node:worker_threads'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import bench from '../../src/motions/bench/index.js'
import {benchPlan} from '../../src/motions/bench/compensation.js'
import {queries} from '../../src/motions/bench/solve-queries.js'
const path=readFileSync('dist/client/index.html','utf8').match(/bench:"(\/opensim-\w+.js)"/)[1]
const code=readFileSync('dist/client'+path,'utf8')
function createWorker(){
 const w=new Worker(`
  const {parentPort}=require('node:worker_threads')
  globalThis.self=globalThis;globalThis.WorkerGlobalScope=class{};globalThis.process=undefined
  self.location={href:'https://localhost/solver.js'}
  self.postMessage=d=>parentPort.postMessage(d)
  parentPort.on('message', data=>self.onmessage({data}))
  ;`+code,{eval:true})
 const adapter={terminate:()=>w.terminate(),postMessage:d=>w.postMessage(d)}
 w.on('message',data=>adapter.onmessage?.({data}))
 w.on('error',e=>adapter.onerror?.(e))
 return adapter
}
const model=bench.createModel(),pose=bench.makePreset(bench.initial),rows=[]
for(const mode of ['major','front','long']){
 const plan=await benchPlan(model,pose,{strength:2.5,massKg:100,heatLevel:2,heatShift:-5},mode,new AbortController().signal,null,createWorker)
 assert.ok(plan.candidates.length)
 for(const c of [plan.locked,plan.candidates[0]]){
  const req=queries({...c.pose,effort:c.settings,solverSide:'r',workingStrength:2.5},1,122).current
  assert.equal(req.demand.matchLoad,false)
  rows.push({mode,req,values:c.values})
 }
}
console.log(JSON.stringify(rows))
