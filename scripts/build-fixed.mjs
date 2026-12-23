// Run from the MotionLab repository root with Node 24, after npm ci && npm run build.
import {Worker} from 'node:worker_threads'
import {readFileSync as read, writeFileSync as write} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
const load=s=>import(pathToFileURL(resolve('src/'+s+'.js')))
const bench=s=>load('motions/bench/'+s)
const {makePreset}=await bench('presets')
const {adaptive}=await load('simulation/adaptive')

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
const config={steps:128,stride:16,atol:[...Array(33).fill(8),.75,.4,50],
  grid:Array.from({length:241},(_,j)=>128*Math.min(1,Math.max(0,1-j/240/.46,(j/240-.56)/.44)))}

let id=0
const records=[]
try{
 for(const v of [5,-5,...Array.from({length:21},(_,i)=>i-10).filter(i=>![0,10,5,-5].includes(i))]){
  const p=makePreset('still')
  p.l.retract=p.r.retract=v
  const path=adaptive(config),points=[]
  while(!path.done){
    const knot=path.next(64)
    worker.postMessage({id:++id,key:'fixed'+v,p,index:null,knot,steps:128})
    const [r]=await once(worker,'message')
    if(r.id!==id||r.error)throw Error([v,knot,r.error])
    path.add(knot,r.row)
    points.push([knot,r.row?.map(z=>Math.round(z*1e5)/1e5)??null])
  }
  records.push({parameters:p,points:points.sort((a,b)=>a[0]-b[0])})
  console.log(v,points.length)
  write('src/motions/bench/fixed-knots.json','[\n'+records.map(r=>JSON.stringify(r)).join(',\n')+'\n]\n')
 }
}finally{await worker.terminate()}
