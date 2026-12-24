import {initialState} from './spec.js'
import {poseOf} from './frames.js'

// One lazy, reusable Worker per mounted editor. Cancel by terminating it,
// so a superseded result cannot populate another task or another posture.
export function forwardClient(path,model,signal){
 let worker,rejectPending
 function dispose(){
  worker?.terminate()
  worker=null
  rejectPending?.(Error('已取消模拟'))
  rejectPending=null
 }
 signal.addEventListener('abort',dispose,{once:true})
 async function solve(p,loss,support){
  if(signal.aborted||rejectPending)throw Error('请先结束当前求解')
  const begin=performance.now(),cold=!worker
  const g=initialState(p,model.geometry(p,.5),loss)
  if(support)g.support=support
  let pending,timer
  try{
   const {frames,reference,physics,muscles,frozen}=await new Promise((resolve,reject)=>{
    pending=rejectPending=reject
    timer=setTimeout(()=>reject(Error('MuJoCo 求解超时')),60000)
    worker??=new Worker(path)
    worker.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data)
    worker.onerror=()=>reject(Error('MuJoCo 加载失败，请确认网络或改用轻量版'))
    worker.onmessageerror=()=>reject(Error('无法读取 MuJoCo 结果'))
    worker.postMessage(g)
   })
   if(frames.length!==201||reference.length!==201)throw Error('缺少回放帧')
   for(const [i,f] of frames.entries()){
    if(f.ms!==i*20||reference[i].ms!==f.ms)throw Error('回放时间不一致')
    f.pose=poseOf(g,f.raw)
    delete f.raw
    f.reference=reference[i]
   }
   return {frames,timing:{cold,physics,muscles,frozen,total:performance.now()-begin}}
  }catch(error){
   if(rejectPending===pending)dispose()
   throw error
  }finally{
   clearTimeout(timer)
   if(rejectPending===pending){
    if(worker)worker.onmessage=worker.onerror=worker.onmessageerror=null
    rejectPending=null
   }
  }
 }
 return {solve,dispose}
}
