import {initSync} from '../../vendor/clarabel/clarabel.mjs'
import {recruit} from './recruit.js'
import {recruitStatic} from '../engine/static-recruit.js'

// Same Clarabel WASM as bench and squat. Reuse an answer only for identical
// kinematics, signed demand and capacity (including per-side experiments).
export function staticSolver(){
 const cache=new Map(),upper=new Map()
 function arm(inputs,compute){
  const key=JSON.stringify(inputs)
  if(!upper.has(key)){
   if(upper.size>=256)upper.delete(upper.keys().next().value)
   upper.set(key,compute())
  }
  return upper.get(key)
 }
 let ready=false
 function connect(draw,bytes){
  try{
   if(!bytes&&typeof STATIC_WASM!=='undefined')bytes=Uint8Array.from(atob(STATIC_WASM),c=>c.charCodeAt(0))
   if(bytes){initSync({module:bytes});ready=true;cache.clear();upper.clear()}
  }catch(e){console.warn('Clarabel unavailable',e)}
 }
 function solve(arms,caps,passive,demand,match,q){
  if(!ready)return recruitStatic(arms,caps,passive,demand,match)
  const key=JSON.stringify([q,demand,caps,match])
  if(cache.has(key))return cache.get(key)
  const b=demand.map((v,j)=>(v-arms.reduce((a,r,i)=>a+r[j]*passive[i],0))/100)
  // At zero net demand the unique least-effort solution is exactly zero.
  // Avoid small positive interior-point iterates during unloaded pre-tension.
  if(b.every(v=>v===0))return {x:caps.map(()=>0),y:caps.map(()=>0),residualNm:0,engine:'analytic zero'}
  // 1x auto-match has no upper bound. A slack common envelope preserves
  // the objective. If it binds, fall back to the unbounded dual solver.
  const scale=match?4:1,capacity=caps.map(c=>c*scale)
  const E=b.map((_,j)=>arms.map((r,i)=>r[j]*capacity[i]/100))
  let result
  try{
   const r=recruit({E,b,capacity,R:[],bias:[]})
   if(r.x&&(!match||Math.max(...r.x)<.99999)){
    const residualNm=Math.max(...demand.map((v,j)=>Math.abs(v-arms.reduce((a,row,i)=>a+row[j]*(r.y[i]+passive[i]),0))))
    if(residualNm<1e-5)result={x:r.x.map(v=>Math.max(0,Math.min(1,v))*scale),y:r.y,residualNm,engine:'Clarabel WASM'}
   }
  }catch(e){console.warn('Clarabel solve failed',e)}
  result??=recruitStatic(arms,caps,passive,demand,match)
  if(cache.size>=1024)cache.delete(cache.keys().next().value)
  cache.set(key,result)
  return result
 }
 return {connect,solve,arm,joint:problem=>ready?recruit(problem):null,dispose(){cache.clear();upper.clear()}}
}
