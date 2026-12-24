import {collectTrial} from './trial-runner.js'
import {recordTrial,analyzeTrial} from '../simulation/trial.js'
import {defaults,personalBody} from '../human/personal.js'
import {forceTint} from '../render/palette.js'

const labels={height:'身高 cm',kg:'体重 kg',thigh:'大腿 %',shin:'小腿 %',torso:'躯干 %',hip:'髋宽 %',
 upper:'上臂 %',lower:'前臂 %',shoulder:'肩宽 %',power:'力量 ×',load:'负重 kg'}
const units=k=>['kg','power','load'].includes(k)?1:100
const keys={thigh:'髋',shin:'膝',foot:'踝',upper_arm:'肩',forearm:'肘',hand:'腕'}
const fmt=(x,n=1)=>Number.isFinite(x)?x.toFixed(n):'—'
const store='motionlab.person/1'
const paint=frame=>{
 const b=frame.simulation.motor
 frame.muscleView='missing'
 frame.tensionColorsBySide={}
 for(const s of ['l','r']){
  const colors=frame.tensionColorsBySide[s]={},high=frame.highlights[s]={}
  for(const g of [...(b?.[s]?.names??[]),...(b?.spine?.names??[])])for(const mesh of g.meshes){
   colors[mesh]=forceTint(g.activation)
   high[mesh]=g.activation
  }
 }
}
export function mountTrial({$,motion,draw,signal,params,pause}){
 const host=document.createElement('details')
 host.id='personal'
 host.innerHTML=`<summary>个体与轨迹 <small>参数调试 · D1–D2</small></summary>
 <p>相对同身高参考体型调比例，腿和躯干会按身高归一。力量单独设置。</p>
 <div class="bodyGrid">${Object.entries(labels).map(([k,label])=>`<label>${label}<input type="number" step="any" name="${k}"></label>`).join('')}</div>
 <p data-measure></p><div class="trialActions"><button class="solid" data-run>按当前动作计算</button><button data-default>参考体型</button>
 <button data-export>导出轨迹</button><button data-import>导入轨迹</button></div>
 <input data-file type="file" accept=".json,application/json" hidden>
 <p data-status role="status">JSON · 本机计算。使用此处的负重与力量。</p>
 <button hidden data-exit>退出回放</button>`
 const panel=$('#loadsPanel')
 if(panel)panel.querySelector('.inspectTitle').after(host)
 else $('aside .scroll').prepend(host)
 const result=document.createElement('section')
 host.after(result)
 result.id='trialResult'
 const get=s=>host.querySelector(s)
 const status=get('[data-status]'),exit=get('[data-exit]'),run=get('[data-run]')
 const input=k=>get('[name="'+k+'"]')
 const field=k=>input(k).valueAsNumber/units(k)
 const readProfile=()=>Object.fromEntries(Object.keys(defaults).map(k=>[k,field(k)]))
 function measure(){
  try{
   const {dimensions:d,personal:b}=personalBody(readProfile())
   get('[data-measure]').textContent='大腿 / 小腿 '+fmt(d.thigh*100)+' / '+fmt(d.shin*100)+' cm · 上臂 / 前臂 '+fmt(d.upper*100)+' / '+fmt(d.lower*100)+' cm'+(b.extrapolated?' · 超出缩放验证范围':'')
  }catch(e){get('[data-measure]').textContent=e.message}
 }
 function write(profile,load){
  for(const [k,v] of Object.entries({...profile,load}))input(k).value=Number((v*units(k)).toFixed(k==='height'||k==='kg'?3:8))
  measure()
 }
 let initial=defaults
 try{initial=personalBody(JSON.parse(localStorage.getItem(store)??'{}')).personal.profile}catch{}
 write(initial,motion.id==='elbow-demo'?5:100)
 let job
 signal?.addEventListener('abort',()=>job?.abort(),{once:true})
 let rows,trial,token=0,selected='l',last
 const main=$('main')
 const end=$('#endTime')
 function clear(){
  token++;job?.abort();job=null;run.disabled=false
  if(rows){
   rows=trial=last=null
   result.innerHTML=''
   host.append(status,exit)
   host.open=true
   main.classList.remove('inTrial')
   end.textContent=motion.duration
   exit.hidden=true
  }
  status.textContent='按当前参数重新计算，或导入三维轨迹 JSON。'
 }
 function reset(){pause();clear();draw()}
 exit.onclick=reset
 get('[data-default]').onclick=()=>{reset();write(defaults,field('load'))}
 host.querySelector('.bodyGrid').oninput=()=>{if(rows||run.disabled)reset();measure()}
 const create=()=>recordTrial(motion,structuredClone(params()),readProfile(),field('load'))
 async function compute(imported){
  pause();clear();draw()
  const id=token
  run.disabled=true
  const stop=()=>signal?.aborted||id!==token
  try{
   status.textContent='准备人体、器械与轨迹…'
   await new Promise(r=>setTimeout(r,25))
   if(stop())return
   const source=imported??create()
   job=new AbortController()
   const data=await collectTrial(motion,source,job.signal,n=>{
    if(!stop())status.textContent='逐帧求解 · '+n+' / '+source.frames.length
   })
   if(stop()||!data)return
   data.forEach(paint)
   const profile=data[0].personal.profile
   write(profile,source.loadKg)
   try{localStorage.setItem(store,JSON.stringify(profile))}catch{}
   rows=data;trial=source
   main.classList.add('inTrial')
   end.textContent=fmt(rows.at(-1).seconds,2)
   host.open=false
   host.after(exit,status,result)
   if(panel)panel.scrollTop=0
   const errors=rows.filter(f=>f.error).length
   const partial=rows.filter(f=>f.simulation.motor?.unmet>.1).length
   const limited=rows.filter(f=>['l','r'].some(s=>f.simulation.motor?.[s]?.limited?.length)).length
   status.textContent=(imported?'导入':'生成')+' '+rows.length+' 帧 · 平衡失败 '+errors+' · 募集缺口 '+partial+' 帧 · 路径超界 '+limited+' 帧'
   exit.hidden=false
   draw()
  }catch(e){if(!stop()){clear();status.textContent=e.message;draw()}}
  finally{if(!stop())run.disabled=false}
 }
 run.onclick=()=>compute()
 const file=get('[data-file]')
 get('[data-import]').onclick=()=>file.click()
 file.onchange=async()=>{
  try{
   const f=file.files[0]
   if(!f)return
   if(f.size>32*1024**2)throw Error('轨迹文件超过 32 MB')
   const source=JSON.parse(await f.text())
   if(!source||typeof source!=='object')throw Error('轨迹内容无效')
   if(!signal?.aborted)await compute(source)
  }catch(e){status.textContent=e.message}
  finally{file.value=''}
 }
 get('[data-export]').onclick=()=>{
  try{
   const source=trial??create()
   if(!trial)analyzeTrial(motion,source).next()
   const a=document.createElement('a')
   a.href=URL.createObjectURL(new Blob([JSON.stringify(source)],{type:'application/json'}))
   a.download=motion.id+'.trial.json';a.click()
   setTimeout(()=>URL.revokeObjectURL(a.href),3000)
  }catch(e){status.textContent=e.message}
 }
 const index=t=>{
  const i=rows.findIndex(f=>f.t>=t)
  return i<0?rows.length-1:i>0&&t-rows[i-1].t<rows[i].t-t?i-1:i
 }
 function show(f,i){
  const b=f.simulation.motor
  const title='<h3>个体回放 · '+(i+1)+' / '+rows.length+'　'+fmt(f.seconds,3)+' s</h3>'
  if(!b){result.innerHTML=title+'<p></p>';result.querySelector('p').textContent=f.error;return}
  const a=b[selected],inv=f.simulation.inverse
  const q=f.personalQ?.[selected],pair=inv.paired
  const peak=b.unmet>.1?b.ledger.reduce((x,y)=>Math.abs(x.error)>Math.abs(y.error)?x:y):null
  const warn=[q?'髋屈曲 '+fmt(q[0],2)+'° · 屈膝 '+fmt(q[2],2)+'°':'',
   q?.[0]>120&&q[0]<=145?'髋部扩展采样（实验范围）':'',
   pair&&Math.abs(pair.change)>.01?(pair.hands?'手':'足')+'部横向力修正 ΔFx '+fmt(pair.change*(selected==='l'?1:-1),1)+' N':'',
   pair?.preload>.01?'双手增载 '+fmt(pair.preload)+' N，杠片支撑 '+fmt(inv.plate.forceN[1])+' N':'',
   f.gripGap>.05?'手杠偏差 '+fmt(f.gripGap*100)+' cm，检查接触':'',f.edge?'端点单侧差分':'',a.limited.length?'下肢角度超出路径表，按边界估算':'',
   peak?peak.axis+' 力矩缺口 '+fmt(b.unmet,2)+' N·m，张力仅为部分解':''].filter(Boolean).join(' · ')
  const open=result.querySelector('details')?.open
  const axis=result.querySelector('select')?.value??(motion.id==='squat'?'l.knee':motion.id==='bench'?'l.shoulderX':'l.hip')
  result.innerHTML=title+(b.r?'<button data-switch>切换到'+(selected==='l'?'右':'左')+'侧</button>':'')+
   '<p>'+warn+'</p><table><tr><th>'+(selected==='l'?'左':'右')+'侧</th><th>净力 N</th><th>反力估算 N</th><th>力矩 N·m</th></tr>'+
   Object.entries(a.joints).map(([k,j])=>'<tr><td>'+keys[k]+'</td><td>'+fmt(Math.hypot(...j.net))+'</td><td>'+fmt(b.unmet>.1?null:j.total)+'</td><td>'+fmt(Math.hypot(...inv.rows[k+'_'+selected].momentNm))+'</td></tr>').join('')+
   '</table><p>力矩取三维模长。反力含等效肌拉力，接触分配为模型假设。</p><details '+(open?'open':'')+'><summary>肌肉路径与力臂</summary><select aria-label="力矩轴"></select><div></div></details>'+
   '<table><tr><th>肌群</th><th>张力 N</th><th>激活</th></tr>'+
   [...a.names,...(b.spine?.names??[])].map(g=>'<tr><td>'+g.label+'</td><td>'+fmt(g.sum)+'</td><td>'+fmt(100*g.activation,0)+'%</td></tr>').join('')+'</table>'
  const swap=result.querySelector('[data-switch]')
  if(swap)swap.onclick=()=>{selected=selected==='l'?'r':'l';show(f,i)}
  const select=result.querySelector('select')
  for(const x of b.ledger.filter(r=>!r.axis.includes('.')||r.axis.startsWith(selected+'.')))select.add(new Option(x.axis,x.axis))
  if(axis&&Array.from(select.options).some(o=>o.value===axis))select.value=axis
  select.onchange=()=>{
   const ledger=b.ledger.find(r=>r.axis===select.value)
   select.nextElementSibling.innerHTML='<p>轴力矩 '+fmt(ledger.target)+' N·m · 残差 '+fmt(ledger.error,3)+' N·m · 附着点为参考骨局部坐标或肩中心相对坐标，单位 mm。— 表示无独立路径。</p>'+
    ledger.terms.map(x=>{
     const id=x.id.replace(/^[lr]\./,''),pair=a.attachments?.[id]
     return '<div class="pathRead"><b>'+id+'</b>　力臂 '+fmt(x.arm*1000,2)+' · 长 '+fmt(x.length*1000)+
      (pair?'<br>'+pair.map(([bone,...xyz])=>bone+' ('+xyz.map(v=>fmt(v*1000)).join(', ')+')').join(' → '):'')+'</div>'
    }).join('')
  }
  select.onchange()
 }
 return {clear,duration:()=>rows?rows.at(-1).seconds-rows[0].seconds:undefined,
  seek:(t,d)=>rows?.[Math.min(rows.length-1,Math.max(0,index(t)+d))]?.t,
  read(t){
   if(!rows)return
   const i=index(t),f=rows[i]
   if(f!==last){show(f,i);last=f}
   return f
  }}
}
