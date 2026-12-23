import test from 'node:test'
import assert from 'node:assert/strict'
import {adaptive} from '../src/simulation/adaptive.js'
import {localReader} from '../src/simulation/local-reader.js'
import {makePreset} from '../src/motions/bench/presets.js'
import {benchSource} from '../src/motions/bench/clip-source.js'

const config={steps:8,stride:4,grid:[0,1,2,3,4,5,6,7,8],atol:[.01]}
test('adaptive refinement never joins two sides of an unsolved point',()=>{
  const path=adaptive(config)
  while(!path.done){
    const i=path.next(4)
    path.add(i,i===4?null:[i*2])
  }
  assert.equal(path.frames[4],null)
  assert.deepEqual(path.frames[5],[10])
  assert.deepEqual(path.frames[3],[6])
})
test('browser jobs discard stale edits, share roles and release the worker',()=>{
  const ac=new AbortController(),calls=[]
  let closed=false
  const w={terminate(){closed=true},postMessage(msg){calls.push(msg)}}
  const reader=localReader({config,signal:ac.signal,draw(){},delay:0,workerFactory:()=>w})
  const read=(k,r)=>reader.at(k,{},.5,r)
  read('old')
  w.onmessage({data:{ready:true}})
  read('new')
  read('new','reference')
  assert.equal(calls.length,1)
  w.onmessage({data:{id:1,row:[5],ms:3}})
  assert.equal(read('new').pending,true)
  assert.equal(calls[1].key,'new')
  w.onmessage({data:{id:2,row:[8],ms:4}})
  assert.deepEqual(read('new','reference').row,[8])
  w.onmessage({data:{id:3,error:'numeric'}})
  assert.deepEqual(read('new').row,[8])
  assert.equal(reader.at('new',{},1,'chart').failed,true)
  ac.abort()
  assert.equal(closed,true)
})
test('Worker failure uses bundled data without network requests',async t=>{
  const ac=new AbortController()
  const original=globalThis.fetch
  t.after(()=>{ac.abort();delete globalThis.motionLabSolvers;delete globalThis.Worker;globalThis.fetch=original})
  globalThis.motionLabSolvers={bench:'/worker.js'}
  globalThis.Worker=class{constructor(){throw Error('disabled')}}
  let calls=0
  globalThis.fetch=async()=>{calls++;throw Error('Unexpected request')}
  const reader=benchSource({draw(){},signal:ac.signal})
  const p=makePreset('optimal')
  const at=()=>reader.read(p,{t:.5},100,2,-5,2.5)
  assert.equal(at().preparing,true)
  await Promise.resolve()
  assert.equal(at().source,'opensim-clip')
  p.grip=73
  assert.equal(at().values.length,33)
  assert.equal(at().source,'opensim-clip')
  assert.equal(calls,0)
})
