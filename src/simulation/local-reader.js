import {adaptive} from '../../packages/engine/adaptive.js'

// One persistent solver, shared between comparison roles. A job never owns
// the display: reads always use the requested parameter key and frame.
export function localReader({url,config,draw,signal,playing=()=>false,
  workerFactory=path=>new Worker(path),delay=72,timeout=30000,limit=12}){
  const cache=new Map(), slots=new Map()
  let worker,ready=false,disabled=false,current,sequence=0,revision=0,watchdog,timer
  const stop=role=>slots.delete(role)
  function dispose(){
    disabled=true
    clearTimeout(watchdog);clearTimeout(timer)
    worker?.terminate()
    slots.clear();cache.clear()
  }
  signal.addEventListener('abort',dispose,{once:true})
  function fail(){
    if(disabled)return
    dispose()
    revision++
    draw()
  }
  function launch(){
    try{
      worker=workerFactory(url)
      worker.onerror=worker.onmessageerror=fail
      worker.onmessage=({data})=>{
        if(disabled)return
        if(!ready){
          if(!data.ready)return fail()
          clearTimeout(watchdog)
          ready=true
          pump()
          return
        }
        if(!current||data.id!==current.id)return
        clearTimeout(watchdog)
        const {job,index,knot}=current
        current=null
        const {row,ms}=data
        const invalid=row!==null&&(!Array.isArray(row)||row.length!==config.atol.length||!row.every(Number.isFinite))
        if(data.error||invalid){
          // A failed background sample must not invalidate an exact pose.
          if(index==null)job.curveFailed=true
          else job.failed=true
          revision++
        }else if(cache.get(job.key)===job){
          job.ms=Math.round(ms)
          if(index!=null)job.exact.set(index,row)
          else if(job.path.add(knot,row))revision++
        }
        if(!playing()&&Array.from(slots.values()).includes(job))draw()
        pump()
      }
      watchdog=setTimeout(fail,timeout)
    }catch{queueMicrotask(fail)}
  }
  function pump(){
    if(disabled||!ready||current)return
    clearTimeout(timer)
    const active=[...new Set([slots.get('current'),...slots.values()])].filter(j=>j&&!j.failed)
    const now=performance.now()
    let wait=Infinity
    for(const job of active){
      if(job.due>now){wait=Math.min(wait,job.due-now);continue}
      // During playback do not queue 60 moving targets per second.
      if((!playing()||!job.exact.size)&&!job.exact.has(job.index))return send(job,job.index)
    }
    if(wait<Infinity){timer=setTimeout(pump,wait+1);return}
    const pending=active.filter(j=>!j.path.done&&!j.curveFailed)
    pending.sort((a,b)=>Number(!!a.path.frames)-Number(!!b.path.frames)||a.path.count-b.path.count)
    if(pending.length){
      const job=pending[0]
      send(job,null,job.path.next(config.grid[job.index]))
    }
  }
  function send(job,index,knot){
    current={job,id:++sequence,index,knot}
    watchdog=setTimeout(fail,timeout)
    try{worker.postMessage({id:sequence,key:job.key,p:job.p,index,knot,steps:config.steps})}
    catch{queueMicrotask(fail)}
  }
  function at(key,p,t,role='current'){
    if(disabled||signal.aborted)return {failed:true}
    const index=Math.round(Math.max(0,Math.min(1,t))*(config.grid.length-1))
    let job=cache.get(key)
    if(role!=='chart'){
      if(!job){
        job={key,p:structuredClone(p),index,path:adaptive(config),exact:new Map(),due:performance.now()+delay}
      }
      slots.set(role,job)
      cache.delete(key);cache.set(key,job)
      if(cache.size>limit){
        const busy=new Set(slots.values())
        for(const [k,v] of cache)if(!busy.has(v)){cache.delete(k);break}
      }
      job.index=index
      if(!worker)launch()
      pump()
    }
    if(job?.failed)return {failed:true}
    if(!job)return {pending:true}
    const info={local:true,progress:job.path.count,done:job.path.done,ms:job.ms}
    if(role!=='chart'&&job.exact.has(index)&&(!playing()||!job.path.frames))return {...info,row:job.exact.get(index),direct:true,done:info.done||!!job.curveFailed}
    if(job.curveFailed)return {failed:true}
    const row=job.path.frames?.[index]
    if(row||job.path.done)return {...info,row}
    return {...info,pending:true,loading:!ready}
  }
  return {at,stop,get revision(){return revision}}
}
