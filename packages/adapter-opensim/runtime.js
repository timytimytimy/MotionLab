import load from '../../vendor/opensim/osim.mjs'
import {cachedEquilibrium} from '../optimizer-clarabel/equilibrium.js'
export {cachedEquilibrium}
// One isolated Emscripten module per model. The adapter checks coordinate and
// muscle order at load time; arbitrary motion code never writes to the heap.
export async function openModel({spec,xml,wasmBinary,logger=console.warn}){
 const {coordinates,muscles,controls,joints,bodies,free=[],cone=[],reaction,gravity,expectedRank}=spec
 const m=muscles.length,n=coordinates.length,d=m+controls.length,width=n+(reaction?3:0)
 const vector=(v,k)=>Array.isArray(v)&&v.length===k&&v.every(Number.isFinite)
 if(!vector(gravity,3)||!m||!n||cone.length&&(!reaction||cone.length!==3))throw Error('Invalid model dimensions')
 const names=[coordinates,muscles,controls,joints,cone,bodies,free]
 for(const list of [...names,reaction?[reaction]:[]]){
  if(list.length>4096||list.some(k=>typeof k!=='string'||!k||/\s/.test(k))||
     list!==bodies&&new Set(list).size!==list.length)throw Error('Invalid model names')
 }
 const api=await load({printErr:logger,print:logger,wasmBinary,locateFile:path=>path})
 api.FS.writeFile('model.osim',xml)
 api.FS.writeFile('model.spec',[...gravity,reaction||'-',...names.flatMap(v=>[v.length,...v])].join(' ')+'\n')
 if(api._callML(0))throw Error('OpenSim model mismatch')
 const ptr=api._bufferML()/8
 const read=(i,k)=>Array.from(api.HEAPF64.subarray(ptr+i,ptr+i+k))
 function call(op,x){
  api.HEAPF64.set(x,ptr)
  if(api._callML(op))throw Error('OpenSim stage '+op)
 }
 function system(q,contacts,scales=Array(m).fill(1),weights){
  if(!vector(q,n)||!vector(scales,m)||scales.some(x=>x<0)||contacts.length!==bodies.length||
    contacts.some(c=>!vector(c.point,3)||!vector(c.forceN,3))||
    weights&&(!vector(weights,d)||weights.some(x=>x<0)))throw Error('Invalid equilibrium input')
  call(3,[...q,...contacts.flatMap(c=>[...c.point,...c.forceN]),...scales])
  const axis=cone.length?read(0,3):null,cos=axis?read(3,1)[0]:null,start=axis?4:0
  const capacity=read(start,m),zero=read(start+m,width)
  const columns=Array.from({length:d},(_,i)=>read(start+m+(i+1)*width,width).map((v,j)=>v-zero[j]))
  const rows=Array.from({length:width},(_,i)=>columns.map(c=>c[i]))
  return {capacity,zero,rows,axis,cos}
 }
 function solve(q,contacts,scales,weights){
  const state=system(q,contacts,scales,weights)
  return equilibrate(state,weights,true)
 }
 const equilibrate=cachedEquilibrium(spec,call,read)
 return {system,equilibrate,defaults:read(0,n),lower:read(n,n),upper:read(2*n,n),solve,
  pose(op,q){
   if(![1,2].includes(op)||!vector(q,n))throw Error('Invalid kinematics input')
   call(op,q)
  },
  positions:()=>Array.from({length:joints.length},(_,i)=>read(3*i,3)),coordinates:()=>read(3*joints.length,n)}
}
