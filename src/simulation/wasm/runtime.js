import {recruitmentStats} from '../recruitment.js'
import load from '../../../vendor/opensim/osim.mjs'
import {recruit} from './recruit.js'
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), norm=v=>Math.hypot(...v),unit=v=>mul(v,1/norm(v))
const mul=(a,s)=>a.map(v=>v*s),sub=(a,b)=>a.map((v,i)=>v-b[i]),add=(a,b)=>a.map((v,i)=>v+b[i])
const list=(n,f)=>Array.from({length:n},(_,i)=>f(i))
// Pivoted, twice orthogonalized row basis. Carry b through identical row operations.
function factor(M){
 const E=[],steps=[],rows=M.map((r,j)=>({r,j}))
 let max=0
 while(rows.length){
  rows.sort((a,b)=>dot(b.r,b.r)-dot(a.r,a.r))
  const {r,j}=rows.shift(),n=norm(r)
  if(!E.length)max=n
  if(!n||n<max*1e-8)break
  const p=mul(r,1/n),updates=[]
  E.push(p);steps.push({j,n,updates})
  for(const row of rows)for(let k=0;k<2;k++){
   const h=dot(row.r,p);row.r=sub(row.r,mul(p,h));updates.push([row.j,h])
  }
 }
 if(!E.length)throw Error('rank '+E.length)
 // Repeat exactly the same operations on each new load vector.
 return rhs=>({E,b:steps.map(({j,n,updates})=>{
  const z=rhs[j]/n
  for(const [i,h] of updates)rhs[i]-=h*z
  return z
 })})
}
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
  const columns=list(d,i=>sub(read(start+m+(i+1)*width,width),zero))
  const rows=list(width,i=>columns.map(c=>c[i]))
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
  positions:()=>list(joints.length,i=>read(3*i,3)),coordinates:()=>read(3*joints.length,n)}
}

export function cachedEquilibrium({muscles,coordinates,controls,reaction,expectedRank},call,read){
 const m=muscles.length,n=coordinates.length,width=n+(reaction?3:0)
 const factors=new WeakMap()
 // Cached systems are valid only at one fixed pose. Loads enter affinely.
 return function equilibrate({capacity,zero,rows,axis,cos},weights,native=false){
  if(!factors.has(rows))factors.set(rows,factor(rows.slice(0,n)))
  const eq=factors.get(rows)(mul(zero.slice(0,n),-1))
  if(expectedRank&&eq.E.length!==expectedRank)throw Error('Unexpected equilibrium rank')
  const problem={...eq,capacity,R:rows.slice(n),bias:zero.slice(n),axis,cos,weights}
  let error='unknown'
  for(const unit of [1000,100,10000,10,1,500,5000]){
   const r=recruit(problem,unit)
   if(!r.x){
    if(unit===1000&&!['unknown','numerical_error'].includes(r.status))return {error:r.status}
    if(error!=='replay')error=r.status
    continue
   }
   if(native)call(4,r.x)
   const check=native?read(0,width):rows.map((row,i)=>zero[i]+dot(row,r.x))
   const accel=Math.max(...check.slice(0,n).map(Math.abs)),force=check.slice(n)
   const violation=axis?norm(force)*cos-dot(force,axis):0
   if(![...r.x,...r.y,accel,violation,r.reactionN].every(Number.isFinite)||accel>.01||violation>1e-4||
      !(norm(sub(force,r.reaction))<=.01)||r.x.slice(0,m).some(x=>x< -1e-6||x>1+1e-6)){
    error='replay';continue
   }
   return {...r,stats:recruitmentStats(r.x,m),accel,cone:violation,controls:Object.fromEntries(controls.map((k,i)=>[k,r.x[m+i]]))}
  }
  return {error}
 }
}
