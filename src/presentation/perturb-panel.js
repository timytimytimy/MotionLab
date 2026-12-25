import {workerMotion} from '../simulation/contract.js'

export function perturbPanel(motion,full,signal,pause){
 const node=document.createElement('section')
 node.className='probe'
 node.innerHTML='<button>从此帧做扰动实验</button><p></p><div></div>'
 const button=node.querySelector('button'),msg=node.querySelector('p'),out=node.querySelector('div')
 let job,trial,index
 const cancel=()=>{
  job?.terminate();job=null
  button.disabled=false
  out.replaceChildren()
 }
 signal?.addEventListener('abort',cancel,{once:true})
 const fmt=n=>n.toFixed(1)
 const render=({base,loss,open,unmet})=>{
  const label=full?'杠心':'手部'
  const end=loss.at(-1),bad=unmet>.1||base.at(-1).released||base.at(-1).max>.25
  const stop=loss.findIndex(r=>r.released||r.max>.25)
  const valid=stop<0?loss.length:stop
  msg.textContent='第 '+(index+1)+' 帧'+(full?'预加载 60 ms':'静止起步')+' · 计时 100 ms 后'+(full?'躯干':'肘部')+'神经驱动降低 60%。'+
   (bad?'基线存在力矩缺口、脱手或超范围，无法归因。':'')+
   (end.released?'握力超限，模拟脱手。':'')+(end.max>.25?'超出局部近似。':'')+
   '仅作短时敏感性实验，未验证个人预测。'
  const table=document.createElement('table')
  table.innerHTML='<tr><th>时刻 ms</th><th>保持</th><th>扰动</th><th>无反馈</th></tr>'+
   loss.map((r,j)=>'<tr><td>'+Math.round(r.time*1000)+'</td>'+[base,loss,open].map(arr=>{
    const a=arr[j]
    return '<td>'+(a.max>.25||a.released?'中止':fmt(1000*a.delta[1]))+'</td>'
   }).join('')+'</tr>').join('')
  const detail=document.createElement('p')
  detail.textContent=label+'竖向位移 mm · 向上为正。'+(valid>5?
   '最后可用时刻 '+Math.round(loss[valid-1].time*1000)+' ms，'+label+'前移 '+fmt(loss[valid-1].delta[2]*1000)+' mm，'+(full?'躯干':'肘部')+'执行肌束张力之和 '+fmt(loss[valid-1].force)+' N。':'')
  out.replaceChildren(detail,table)
 }
 button.onclick=()=>{
  pause()
  cancel()
  const url=globalThis.motionLabSolvers?.mujoco
  if(!url){msg.textContent='需要带 MuJoCo 的完整版。';return}
  button.disabled=true
  msg.textContent='本机 MuJoCo 正向积分中…'
  const fail=text=>{cancel();msg.textContent=text}
  try{
   const w=job=new Worker(url)
   w.onmessage=({data})=>{
    if(job!==w)return
    cancel()
    if(data.error)fail(data.error)
    else render(data)
   }
   w.onerror=()=>{if(job===w)fail('正向计算未完成')}
   // Input boundary deliberately removes all prior and future pose samples.
   w.postMessage({forward:{...workerMotion(motion),trial:{...trial,frames:[trial.frames[index]]},index:0,loss:.6}})
  }catch(e){fail(e.message)}
 }
 return {node,reset:cancel,bind(t,i){
  if(t===trial&&i===index)return
  cancel();trial=t;index=i
  msg.textContent='单帧静态起步 · 对比保持、驱动下降和关闭反馈。'
 }}
}
