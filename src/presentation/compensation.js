// The experiment is explicit, never triggered by timeline playback.
export function compensationPanel({host,signal,pause,title,modes,labels,note,describe,search,apply,capacity}){
 const el=document.createElement('details')
 el.className='ml-plan'
 el.innerHTML=`<summary>代偿实验 · ${title}</summary>
 <label><input type="checkbox" class="fixed" checked disabled> 固定力量上限</label>
 <div class="row"><select aria-label="代偿条件"></select><button type="button" class="run">搜索代偿</button></div>
 <small></small><div class="feedback" aria-live="polite"></div><div class="result" hidden>
 <select aria-label="候选姿态" class="solutions"></select>
 <table><thead><tr><th>指标</th><th>原始</th><th>受限</th><th>调整后</th></tr></thead><tbody></tbody></table>
 <div class="row"><button type="button" class="apply">应用调整</button><button type="button" class="undo">恢复实验前</button></div></div></details>`
 host.before(el)
 const get=s=>el.querySelector(s),choice=get('select'),run=get('.run'),fixed=get('.fixed')
 const feedback=get('.feedback'),out=get('.result'),solutions=get('.solutions')
 for(const [id,name] of modes)choice.add(new Option(name,id))
 let current,key,original,controller,applying=false
 const stop=()=>{controller?.abort();controller=null;run.disabled=false;out.hidden=true;feedback.textContent=''}
 signal.addEventListener('abort',stop,{once:true})
 function explain(){get('small').textContent=note(choice.value)}
 explain()
 choice.onchange=()=>{stop();explain()}
 fixed.onchange=()=>{stop();capacity(fixed.checked,current)}
 const fmt=v=>Number.isFinite(v)?v.toFixed(1):'—'
 run.onclick=async()=>{
  pause()
  stop()
  const job=controller=new AbortController()
  original=structuredClone(current)
  run.disabled=true
  feedback.textContent='正在重算接触、力矩和肌力…'
  try{
   const result=await search(original,choice.value,job.signal,(i,n)=>{
    if(!job.signal.aborted)feedback.textContent='已求解 '+i+' / '+n
   })
   if(job.signal.aborted)return
   const {before,locked,candidates,total,rejected}=result
   const reasons=Object.entries(rejected).map(([k,n])=>k+' '+n).join(' · ')
   const msg=[before.reason&&'原始 '+before.reason,locked.reason&&'受限 '+locked.reason].filter(Boolean).join(' · ')
   solutions.hidden=get('.apply').hidden=get('.undo').hidden=!candidates.length
   solutions.replaceChildren()
   candidates.slice(0,5).forEach((c,i)=>solutions.add(new Option((i+1)+' · '+describe(c),i)))
   function show(){
    const c=candidates[+solutions.value]??{}
    feedback.textContent=!candidates.length?'在 '+total+' 个姿态中未找到满足约束的解。'+reasons:[candidates.length+' / '+total+' 个候选通过',msg,c.approximate?'关节边界近似':'',
     c.pose===locked.pose?'保留原姿态':'',reasons].filter(Boolean).join(' · ')
    get('tbody').replaceChildren(...labels.map((label,i)=>{
     const row=document.createElement('tr')
     for(const text of [label,...[before,locked,c].map(r=>fmt(r.values?.[i]))]){
      row.insertCell().textContent=text
     }
     return row
    }))
   }
   solutions.onchange=show
   show();out.hidden=false
   const change=c=>{
    pause();applying=true
    try{apply(c,original)}finally{applying=false}
   }
   get('.apply').onclick=()=>change(candidates[+solutions.value])
   get('.undo').onclick=()=>change(null)
  }catch(e){if(!job.signal.aborted)feedback.textContent=e.message}
  finally{if(controller===job)run.disabled=false}
 }
 return (p,options,isFixed)=>{
  const next=JSON.stringify([p,options])
  if(next!==key&&!applying)stop()
  current={p,options};key=next;fixed.checked=true
 }
}
