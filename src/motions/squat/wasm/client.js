import {staticSolver} from './static.js'
// Only the independent perturbation trial needs the worker. Replies are
// cached under their own input, never used as a substitute for the new pose.
export function localUpper(){
 const cache=new Map(),pending=new Map()
 let worker,ready=false,busy=false,failed=false,revision=0,refresh,timer
 function pump(){
  if(!ready||busy||!pending.size)return
  const batch=[...pending].slice(0,12)
  busy=true
  worker.postMessage(batch)
 }
 function fail(){
  failed=true;ready=false;pending.clear();worker?.terminate();revision++;refresh?.()
 }
 let solve
 function connect(draw,bytes){
  refresh=draw
  try{
   if(!bytes&&typeof STATIC_WASM!=='undefined')bytes=Uint8Array.from(atob(STATIC_WASM),c=>c.charCodeAt(0))
   if(bytes)solve=staticSolver(bytes)
  }catch(e){console.warn('Upper solver unavailable',e)}
 }
 function startTrial(){
  if(!globalThis.motionLabSolvers?.squat)return
  try{
   worker=new Worker(globalThis.motionLabSolvers.squat)
   worker.onerror=fail
   worker.onmessage=({data})=>{
    if(data.failure)return fail()
    if(data==='ready')ready=true
    else{
     for(const [key,result] of data){
      pending.delete(key);cache.set(key,result)
      if(cache.size>1200)cache.delete(cache.keys().next().value)
     }
     busy=false;revision++
     refresh?.()
    }
    pump()
   }
  }catch{failed=true}
 }
 function read(p,pitch,pressure,hand,coupling,power=1){
  return queryState({rack:p.rack,pitch,pressure,hand,power,shoulder:p.grip===(p.rack==='high'?76:82),...coupling})
 }
 function queryState(query){
  const key=JSON.stringify(query)
  if(!query.trial){
   if(!solve)return null
   if(!cache.has(key)){
    if(cache.size>=1200)cache.delete(cache.keys().next().value)
    cache.set(key,{...solve(query),source:'OpenSim 系数 · WASM'})
   }
   return cache.get(key)
  }
  if(!worker&&!failed)startTrial()
  if(!worker||failed)return null
  if(cache.has(key))return {...cache.get(key),source:'OpenSim WASM'}
  if(!pending.has(key)){
   if(pending.size>=320)pending.delete(pending.keys().next().value)
   pending.set(key,query)
   if(!timer)timer=setTimeout(()=>{timer=null;pump()},12)
  }
  return {source:ready?'正在求解':'正在加载 OpenSim',pending:true}
 }
 return {read,queryState,connect,get canCouple(){return !!solve},get revision(){return revision},dispose(){
  refresh=null;clearTimeout(timer);worker?.terminate();pending.clear();cache.clear()
 }}
}
