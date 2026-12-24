import {collectTrial} from './trial-runner.js'
import {recordTrial,analyzeTrial} from '../simulation/trial.js'
import {defaults,personalBody} from '../human/personal.js'
import {calibration,legStrength} from '../biomechanics/human/strength.js'
import {physics} from '../biomechanics/human/physical.js'
import {descriptor} from '../simulation/contract.js'
import {groups} from '../biomechanics/human/leg/index.js'
import {forceTint} from '../render/palette.js'

const labels={height:'身高 cm',kg:'体重 kg',thigh:'大腿 %',shin:'小腿 %',torso:'躯干 %',hip:'髋宽 %',
 upper:'上臂 %',lower:'前臂 %',shoulder:'肩宽 %',power:'力量 ×',gripN:'单手上限 N',load:'负重 kg'}
const units=k=>['kg','power','load','gripN'].includes(k)?1:100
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
 const full=descriptor(motion).scope==='body-bar'
 const host=document.createElement('details')
 host.id='personal'
 host.innerHTML=`<summary>个体与轨迹 <small>M3 · 肌腱与募集</small></summary>
 <p>五个动作共用人体档案。按本面板负重与能力求解，力量固定。外部旧版面板仅供示范对照。</p>
 <div class="bodyGrid">${Object.entries(labels).map(([k,label])=>`<label>${label}<input type="number" step="any" name="${k}"></label>`).join('')}</div>
 <p data-measure></p><div class="trialActions"><button class="solid" data-run>按当前动作计算</button><button data-default>参考体型</button>
 <button data-export>导出轨迹</button><button data-import>导入轨迹</button></div>
 <input data-file type="file" accept=".json,application/json" hidden>
 <p data-status role="status">JSON · 本机计算。使用此处的负重与力量。</p>
 <button hidden data-exit>退出回放</button>`
 host.querySelector('.bodyGrid').insertAdjacentHTML('beforeend',`
 <label>容量来源<select name="capacityMode"><option value="v70">V70 参考容量</option><option value="size">按体型估计</option></select></label>
 <label>募集代价<select name="weighting"><option value="volume">体积 / 容量加权</option><option value="activation">等权对照</option></select></label>`)
 if(full)host.querySelector('[data-measure]').insertAdjacentHTML('afterend',
  '<p>V70 采用下肢与躯干 2.5 倍主动容量先验。体型估计按体重与身高的相对比例缩放。下肢按体积代理加权，上肢按容量加权。</p>'+
  '<p>可选标定 · 髋屈 90°、膝屈 60°、踝中立时的单侧最大等长力矩，扣除被动力矩后填写。左右对称，已填肌群覆盖力量倍率。留空使用估计值。</p>')
 if(full)host.querySelector('.bodyGrid').insertAdjacentHTML('beforeend',`
 <label>伸髋 N·m<input name="hipMVC" type="number" min="0" step="any"></label>
 <label>伸膝 N·m<input name="kneeMVC" type="number" min="0" step="any"></label>
 <label>跖屈 N·m<input name="ankleMVC" type="number" min="0" step="any"></label>
 <label>腹压 kPa<input name="pressure" type="number" min="0" max="20" step="any"></label>
 <label>背伸上限 %<input name="back" type="number" min="0" max="100"></label>
 <label>局部限制<select name="region">${groups.map(g=>'<option value="'+g.id+'">'+g.label+'</option>').join('')}</select></label>
 <label>保留能力 %<input name="limit" type="number" min="0" max="100"></label>`)
 else host.querySelector('[name=gripN]').parentNode.hidden=true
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
   if(full){
    const mode=input('capacityMode').value
    const probes=calibration(b,mode)
    const factors=legStrength(b,{capacityMode:mode,power:b.profile.power})
    const values=Object.entries(probes).map(([k,c])=>{
     const measured=Number(input(k).value)
     return measured>0?fmt(measured,0)+'（输入）':fmt(c.torque(factors[c.indices[0]]),0)
    })
    get('[data-measure]').textContent+='。局部限制前单侧估计 · 伸膝 / 伸髋 / 跖屈 '+values.join(' / ')+' N·m'
   }
  }catch(e){get('[data-measure]').textContent=e.message}
 }
 function write(profile,load,c={}){
  input('capacityMode').value=c.capacityMode??'v70'
  input('weighting').value=c.weighting??'volume'
  if(full){
   for(const k of ['hipMVC','kneeMVC','ankleMVC'])input(k).value=c[k]||''
   input('pressure').value=(c.pressurePa??physics.pressurePa)/1000
   input('back').value=c.backLimit??100
   input('limit').value=c.limit??100
   input('region').value=c.region??groups[0].id
  }
  for(const [k,v] of Object.entries({...profile,load}))input(k).value=Number((v*units(k)).toFixed(k==='height'||k==='kg'?3:8))
  measure()
 }
 let initial=defaults
 try{initial=personalBody(JSON.parse(localStorage.getItem(store)??'{}')).personal.profile}catch{}
 write(initial,full?100:5)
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
 const create=()=>recordTrial(motion,structuredClone(params()),readProfile(),field('load'),61,{
  capacityMode:input('capacityMode').value,weighting:input('weighting').value,...(full?{
  hipMVC:Number(input('hipMVC').value),kneeMVC:Number(input('kneeMVC').value),ankleMVC:Number(input('ankleMVC').value),
  pressurePa:input('pressure').valueAsNumber*1000,limit:input('limit').valueAsNumber,
  backLimit:input('back').valueAsNumber,region:input('region').value}: {})})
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
   write(profile,source.loadKg,source.controls)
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
   const count=code=>rows.filter(f=>f.issues.some(x=>x.code===code)).length
   status.textContent=(imported?'导入':'生成')+' '+rows.length+' 帧'+(!imported&&source.timing?' · 支撑约束调整时长 '+source.timing.seconds.toFixed(2)+' → '+source.frames.at(-1).seconds.toFixed(2)+' 秒':'')+' · 接触或平衡失败 '+errors+' · 募集缺口 '+partial+' 帧 · 路径超界 '+limited+' 帧 · 握力超限 '+count('grip-limit')+' 帧 · 实验编号 '+data[0].run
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
  if(!b){
   result.innerHTML=title+'<p></p>'
   const x=f.issues.find(x=>x.impact==='invalid')
   result.querySelector('p').textContent=f.error+(x?.value==null?'':' · '+fmt(x.value,4)+' '+x.unit)
   return
  }
  const a=b[selected],inv=f.simulation.inverse
  const q=f.personalQ?.[selected],pair=inv.paired
  const peak=b.unmet>.1?b.ledger.reduce((x,y)=>Math.abs(x.error)>Math.abs(y.error)?x:y):null
  const labels={'history-interrupted':'历史曾中断，后续疲劳仅供参考','grip-limit':'单手需求超限','couple-limit':'握杠力偶超限','activation-floor':'最低激活无法达到','v1-controls-unknown':'旧版轨迹未记录能力限制','scaling-range':'体型超出验证范围','path-domain':'路径超界'}
  const warning=f.issues.filter(x=>labels[x.code]).map(x=>labels[x.code]+(x.value==null?'':' '+fmt(x.value)+' / '+fmt(x.bound)+' '+x.unit))
  const peakHand=Math.max(0,...(inv.grip?.contacts??[]).filter(c=>c.id.startsWith('hand-')).map(c=>Math.hypot(...c.forceN)))
  const warn=[f.provenance.migrated?'旧版本输入已按 M3 重算':'',
   inv.redistributed?(inv.redistributed==='hands'?'掌面':'足底')+'接触力与募集联合调整':'',
   f.outputs.tension==='experimental'?'实验估算':'仅供诊断 · 不报告完整反力',...new Set(warning),
   full?'单手需求峰值 '+fmt(peakHand)+' / '+fmt(f.personal.profile.gripN)+' N':'局部屈肘 · 肘前绕行与伸肘滑轮估算',
   q?'髋屈曲 '+fmt(q[0],2)+'° · 屈膝 '+fmt(q[2],2)+'°':'',
   q?.[0]>120&&q[0]<=155?'髋部扩展几何（实验范围）':'',
   pair&&Math.abs(pair.change)>.01?(pair.hands?'手':'足')+'部横向力修正 ΔFx '+fmt(pair.change*(selected==='l'?1:-1),1)+' N':'',
   pair?.preload>.01?'双手增载 '+fmt(pair.preload)+' N，杠片支撑 '+fmt(inv.plate.forceN[1])+' N':'',
   f.gripGap>.05?'手杠偏差 '+fmt(f.gripGap*100)+' cm，检查接触':'',f.edge?'端点单侧差分':'',a.limited.length?'路径超界或绕行分支不确定':'',
   peak?peak.axis+' 力矩缺口 '+fmt(b.unmet,2)+' N·m，张力仅为部分解':''].filter(Boolean).join(' · ')
  const vl=a.fibers?.vaslat,pt=a.patella
  const tissue=vl?'<p>股外侧肌 '+fmt(vl.forceN)+' N · 主动 '+fmt(vl.activeN)+' / 被动 '+fmt(vl.passiveN)+' N · 等长容量 '+fmt(vl.f0)+' N · 肌腱应变 '+fmt(100*vl.strain,2)+'%</p>'+
   (pt?.valid?'<p>股四头肌各束张力之和 '+fmt(pt.quadricepsN)+' N · 等效髌腱 '+fmt(pt.patellarN)+' N · 传力比 '+fmt(pt.ratio,3)+
    (f.outputs.reaction==='experimental'?' · 髌股合反力估算 '+fmt(pt.patellofemoralN)+' N':'')+'</p>':'<p>髌腱传力无法确定</p>'):''
  const open=result.querySelector('details')?.open
  const axis=result.querySelector('select')?.value??(motion.id==='squat'?'l.knee':motion.id==='bench'?'l.shoulderX':'l.hip')
  result.innerHTML=title+(b.r?'<button data-switch>切换到'+(selected==='l'?'右':'左')+'侧</button>':'')+
   '<p>'+warn+'</p><table><tr><th>'+(selected==='l'?'左':'右')+'侧</th><th>净力 N</th><th>反力估算 N</th><th>力矩 N·m</th></tr>'+
   Object.entries(a.joints).map(([k,j])=>'<tr><td>'+keys[k]+'</td><td>'+fmt(Math.hypot(...j.net))+'</td><td>'+fmt(f.outputs.reaction==='experimental'?j.total:null)+'</td><td>'+fmt(Math.hypot(...inv.rows[k+'_'+selected].momentNm))+'</td></tr>').join('')+
   '</table><p>力矩取三维模长。反力含等效肌拉力，接触分配为模型假设。</p>'+tissue+'<details '+(open?'open':'')+'><summary>肌肉路径与力臂</summary><select aria-label="力矩轴"></select><div></div></details>'+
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
     const id=x.id.replace(/^[lr]\./,''),pair=a.attachments?.[id],route=a.routing?.[id]
     const fiber=a.fibers?.[id]
     return '<div class="pathRead"><b>'+id+'</b>　力臂 '+fmt(x.arm*1000,2)+' · 长 '+fmt(x.length*1000)+
      (fiber?'<br>主动 '+fmt(fiber.activeN)+' / 被动 '+fmt(fiber.passiveN)+' N · 纤维速度 '+fmt(fiber.velocity,3)+' m/s · 肌腱应变 '+fmt(fiber.strain*100,2)+'%':'')+
      (route?'<br>绕行面合力 '+route.wraps.map(w=>w.id+' '+fmt(Math.hypot(...w.forceN),1)+' N').join(' · '):'')+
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
