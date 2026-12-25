import {trialSeries} from './tension-series.js'
import {historyQuality} from '../simulation/demand.js'
import {boundaries,activity,limits,detail} from './physiology-panel.js'
import {demandPanel,sectionReport} from './demand-panel.js'
import {perturbPanel} from './perturb-panel.js'
import {backReference} from '../biomechanics/human/axial.js'
import {trialRunner} from './trial-runner.js'
import {recordTrial,analyzeTrial} from '../simulation/trial.js'
import {defaults,personalBody} from '../human/personal.js'
import {calibration,legStrength,upperStrength,areaScale} from '../biomechanics/human/strength.js'
import {physics} from '../biomechanics/human/physical.js'
import {descriptor,regionalKeys} from '../simulation/contract.js'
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
export function mountTrial({$,motion,draw,signal,params,pause,onSide,onArchive}){
 const full=descriptor(motion).scope==='body-bar'
 const regional=regionalKeys.filter(k=>full||['elbowMVC','tricepsMVC'].includes(k))
 const mvc={backMVC:'背伸',elbowMVC:'屈肘',tricepsMVC:'伸肘',wristMVC:'屈腕',shoulderMVC:'肩屈'}
 const overview=demandPanel(),runner=trialRunner(signal)
 const probe=perturbPanel(motion,full,signal,pause)
 const host=document.createElement('details')
 host.id='personal'
 host.innerHTML=`<summary>个体与轨迹 <small>V92 · 分层求解</small></summary>
 <div class="solvePlan">
 <label>求解层级<select name="level" aria-label="求解层级">
 <option value="1">L1 · 运动学</option><option value="2">L2 · 净力矩</option>
 <option value="3">L3 · 肌肉募集</option><option selected value="4">L4 · 组织受力</option></select></label>
 <label>接触模式<select name="joint" aria-label="接触模式">
 <option value="yes">联合求解</option><option value="no">固定接触分配</option></select></label>
 </div><p data-info></p>
 <div class="bodyGrid">${Object.entries(labels).map(([k,label])=>`<label>${label}<input type="number" step="any" name="${k}"></label>`).join('')}</div>
 <p data-measure></p><div class="trialActions"><button class="solid" data-run>按当前动作计算</button><button data-default>参考体型</button>
 <button data-export>导出轨迹</button><button data-import>导入轨迹</button></div>
 <input data-file type="file" accept=".json,application/json" hidden>
 <p data-status role="status">JSON · 本机计算。使用此处的负重与力量。</p>
 <button hidden data-exit>退出回放</button>`
 host.querySelector('.bodyGrid').insertAdjacentHTML('beforeend',`
 <label>容量来源<select name="capacityMode"><option value="size">按体型估计</option><option value="reference">原始模型容量</option></select></label>
 <label>募集代价<select name="weighting"><option value="volume">体积 / 容量加权</option><option value="activation">等权对照</option></select></label>`)
 host.querySelector('[data-measure]').insertAdjacentHTML('beforebegin',
  '<details class="mvc"><summary>等长力量标定 · 可选</summary><p>填写扣除被动组织后的最大力矩。肘屈 90°。'+
  (full?'髋屈 90°、膝屈 60°、踝与腕中立，肩屈从手臂下垂位测量。背伸采用中立位 L5/S1 双侧合计，其余为单侧，左右对称。':'')+
  '已填项覆盖力量倍率，留空按模型估算。</p><div class="bodyGrid"></div></details>')
 const tests=host.querySelector('.mvc .bodyGrid')
 for(const k of regional)tests.insertAdjacentHTML('beforeend','<label>'+mvc[k]+' N·m<input name="'+k+'" type="number" min="0" max="2500" step="any"></label>')
 if(full)host.querySelector('.bodyGrid').insertAdjacentHTML('beforeend',`
 <label>伸髋 N·m<input name="hipMVC" type="number" min="0" step="any"></label>
 <label>伸膝 N·m<input name="kneeMVC" type="number" min="0" step="any"></label>
 <label>跖屈 N·m<input name="ankleMVC" type="number" min="0" step="any"></label>
 <label>腹压 kPa<input name="pressure" type="number" min="0" max="20" step="any"></label>
 <label>背伸上限 %<input name="back" type="number" min="0" max="100"></label>
 <label>局部限制<select name="region">${groups.map(g=>'<option value="'+g.id+'">'+g.label+'</option>').join('')}</select></label>
 <label>保留能力 %<input name="limit" type="number" min="0" max="100"></label>`)
 else host.querySelector('[name=gripN]').parentNode.hidden=true
 if(full)for(const k of ['hipMVC','kneeMVC','ankleMVC'])tests.append(host.querySelector('[name="'+k+'"]').parentNode)
 if(full)host.querySelector('.mvc').insertAdjacentHTML('beforeend',`
  <details><summary>多角度测力 · 选填</summary>
  <p>同一部位请留空上面的单点值。每行两角度（度）和实测主动等长力矩（N·m），空格分隔，2–12 组。统一拟合该区域力量，误差在回放显示。伸髋另在已测髋膝角范围内插值，约束肌群驱动。</p>
  <label class="protocol">单侧伸髋 · 髋屈 0–120、膝屈 0–140、力矩<textarea name="hipTests" rows="2" placeholder="髋屈角 膝屈角 力矩"></textarea></label>
  <label class="protocol">单侧伸膝 · 髋屈 0–120、膝屈 0–140、力矩<textarea name="kneeTests" rows="2" placeholder="髋屈角 膝屈角 力矩"></textarea></label>
  <label class="protocol">双侧背伸 · 腰屈 −4–36、胸屈 0–18、力矩<textarea name="backTests" rows="2" placeholder="腰屈角 胸屈角 力矩"></textarea></label>
  <p>髋内收与踝中立。背伸以骨盆为基准，扣除腹压及被动贡献。请仅录入已有独立测量。</p></details>`)
 host.querySelector('[data-measure]').insertAdjacentHTML('beforebegin',limits(full))
 const panel=$('#loadsPanel')
 if(panel)panel.querySelector('.inspectTitle').after(host)
 else $('aside .scroll').prepend(host)
 host.open=true
 host.querySelector('.bodyGrid').before(host.querySelector('.trialActions'))
 const result=document.createElement('section')
 host.after(result)
 result.id='trialResult'
 if(panel){
  const legacy=document.createElement('button')
  legacy.className='archiveToggle'
  legacy.onclick=()=>{
   const open=panel.classList.toggle('showArchive')
   if(open)onArchive?.()
   legacy.textContent=open?'收起 V71 演示 · 旧倍率仅供对照':'展开 V71 演示 · 含历史倍率'
  }
  legacy.textContent='展开 V71 演示 · 含历史倍率'
  result.after(legacy)
  signal?.addEventListener('abort',()=>{panel.classList.remove('showArchive');legacy.remove()},{once:true})
 }
 const get=s=>host.querySelector(s)
 const status=get('[data-status]'),exit=get('[data-exit]'),run=get('[data-run]')
 const input=k=>get('[name="'+k+'"]')
 function plan(){
  const level=Number(input('level').value)
  return {level,joint:full&&level>=3&&input('joint').value==='yes'}
 }
 function describe(){
  const {level,joint}=plan()
  const contact=input('joint')
  contact.disabled=level<3||!full
  contact.parentElement.hidden=contact.disabled
  get('[data-info]').textContent=[
   '', '仅回放姿态与几何检查，跳过动力学和肌肉求解。',
   '按基础接触分配计算净力矩，不估计肌力。联合求解可能改变负荷分配。',
   '计算肌肉张力、激活与疲劳。',full?'含椎间受力、应力、肌腱和募集缺口诊断。':'含左肘肌腱估算。'
  ][level]+(level<3?'':full?(joint?'允许募集反馈调整接触力。':'使用 L2 的接触分配。'):'屈肘仅计算左前臂与手。')
 }
 describe()
 const field=k=>input(k).valueAsNumber/units(k)
 const readProfile=()=>Object.fromEntries(Object.keys(defaults).map(k=>[k,field(k)]))
 function measure(){
  try{
   const {dimensions:d,personal:b}=personalBody(readProfile())
   get('[data-measure]').textContent='大腿 / 小腿 '+fmt(d.thigh*100)+' / '+fmt(d.shin*100)+' cm · 上臂 / 前臂 '+fmt(d.upper*100)+' / '+fmt(d.lower*100)+' cm'+(b.extrapolated?' · 超出缩放验证范围':'')
   const mode=input('capacityMode').value
   const fit=upperStrength(b,{capacityMode:mode})
   const base=areaScale(b,mode)*b.profile.power
   const estimates={elbowMVC:fit.flex,tricepsMVC:fit.ext,wristMVC:fit.hand,shoulderMVC:fit.shoulder.Nm,backMVC:backReference*b.scale.torso}
   for(const k of regional)input(k).placeholder='先验 '+fmt(estimates[k]*base,0)
   if(full){
    const probes=calibration(b,mode)
    const factors=legStrength(b,{capacityMode:mode,power:b.profile.power})
    const values=Object.entries(probes).map(([k,c])=>{
     const measured=Number(input(k).value)
     return measured>0?fmt(measured,0)+'（输入）':fmt(c.torque(factors[c.indices[0]]),0)
    })
    get('[data-measure]').textContent+='。伸髋能力在髋屈 30°–90° 的变化趋势与一组公开测力结果不一致，请勿据此判断个人力量。局部限制前单侧估计 · 伸膝 / 伸髋 / 跖屈 '+values.join(' / ')+' N·m'
   }
  }catch(e){get('[data-measure]').textContent=e.message}
 }
 function write(profile,load,c={}){
  input('capacityMode').value=c.capacityMode==='reference'?'reference':'size'
  for(const k of regional)input(k).value=c[k]||''
  input('driveMin').value=(c.drive?.minimum??0)*100
  input('driveAxis').value=c.drive?.axis??'elbow'
  if(full)boundaries.forEach((k,i)=>input(k).value=(c.breathing?.[i]??1)*100)
  input('weighting').value=c.weighting??'volume'
  if(full){
   for(const k of ['hipMVC','kneeMVC','ankleMVC'])input(k).value=c[k]||''
   for(const k of ['hip','knee','back'])input(k+'Tests').value=c.tests?.[k]?.map(row=>row.join(' ')).join('\n')??''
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
 const mvcKeys=[...regional,...(full?['hipMVC','kneeMVC','ankleMVC']:[])]
 let saved={}
 try{saved=JSON.parse(localStorage.getItem(store+'.mvc')??'{}')??{}}catch{}
 write(initial,full?100:5,saved)
 let job
 signal?.addEventListener('abort',()=>job?.abort(),{once:true})
 let quality,rows,trial,series,token=0,selected='l',last
 const main=$('main')
 const end=$('#endTime')
 function clear(){
  probe.reset();token++;job?.abort();job=null;run.disabled=false
  if(rows){
   rows=trial=last=series=null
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
 host.oninput=e=>{
  if(rows||run.disabled)reset()
  if(['level','joint'].includes(e.target.name))describe()
  else measure()
 }
 function readTests(){
  const data={}
  for(const name of ['hip','knee','back']){
   const raw=input(name+'Tests').value.trim()
   if(raw)data[name]=raw.split(/\n+/).map(line=>line.trim().split(/[\s,，]+/).map(Number))
  }
  return Object.keys(data).length?data:undefined
 }
 const create=()=>recordTrial(motion,structuredClone(params()),readProfile(),field('load'),61,{
  ...Object.fromEntries(regional.map(k=>[k,Number(input(k).value)])),
  drive:{axis:input('driveAxis').value,minimum:input('driveMin').valueAsNumber/100},
  capacityMode:input('capacityMode').value,weighting:input('weighting').value,...(full?{
  breathing:boundaries.map(k=>input(k).valueAsNumber/100),
  tests:readTests(),hipMVC:Number(input('hipMVC').value),kneeMVC:Number(input('kneeMVC').value),ankleMVC:Number(input('ankleMVC').value),
  pressurePa:input('pressure').valueAsNumber*1000,limit:input('limit').valueAsNumber,
  backLimit:input('back').valueAsNumber,region:input('region').value}: {})},{retime:false,contactHz:120})
 async function compute(imported,replay=false){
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
   const options=plan(),started=performance.now()
   const data=await runner.collect(motion,source,job.signal,n=>{
    if(!stop())status.textContent='逐帧求解 · '+n+' / '+source.frames.length
   },options)
   if(stop()||!data)return
   const elapsed=performance.now()-started
   data.forEach(paint)
   const profile=data[0].personal.profile
   write(profile,source.loadKg,source.controls)
   try{localStorage.setItem(store,JSON.stringify(profile))
    const stored=Object.fromEntries(mvcKeys.map(k=>[k,Number(input(k).value)]))
    localStorage.setItem(store+'.mvc',JSON.stringify({...saved,...stored}))}catch{}
   const fitReport=options.level>1&&overview.bind(motion,source,data)
   series=options.level>=3?trialSeries(data):null
   rows=data;quality=historyQuality(rows);trial=source
   main.classList.add('inTrial')
   end.textContent=fmt(rows.at(-1).seconds,2)
   host.open=false
   host.after(exit,status)
   if(panel)panel.scrollTop=0
   const errors=rows.filter(f=>f.error).length
   const partial=rows.filter(f=>f.simulation.motor?.unmet>.1).length
   const limited=rows.filter(f=>['l','r'].some(s=>f.simulation.motor?.[s]?.limited?.length)).length
   const count=code=>rows.filter(f=>f.issues.some(x=>x.code===code)).length
   const {level,joint,reused,cached}=rows[0].provenance.solve
   const mode=level<2?'姿态':!full?'左肘':joint?'联合求解':'固定接触分配'
   const cache=reused?'复用至 L'+reused:cached?'首次计算':'长轨迹未缓存'
   status.textContent=(replay?'复算':imported?'导入':'生成')+' '+rows.length+' 帧 · L'+level+' '+mode+' · '+fmt(elapsed,0)+' ms（含传输） · '+cache+
    (source.timing?' · 时长 '+fmt(source.timing.seconds,2)+' → '+fmt(source.frames.at(-1).seconds,2)+' 秒':'')+
    (level===1?' · 几何异常 ':' · 接触或平衡失败 ')+errors+
    (level>=3?' · 募集缺口 '+partial+' 帧 · 路径超界 '+limited+' 帧':' · 未求解肌肉')+
    (level>=2&&full?' · 握力超限 '+count('grip-limit')+' 帧':'')+' · 实验编号 '+data[0].run
   if(level>=3){
    const retries=rows.filter(f=>f.simulation.inverse?.shoulderRetry).length
    if(retries)status.textContent+=' · 双手重分配恢复肩支撑 '+retries+' 帧'
    const affected=rows.filter(f=>f.validity==='partial').length
    if(count('socket-support'))status.textContent+=' · 肩关节支撑不足 '+count('socket-support')+' 帧'
    if(affected)status.textContent+=' · 部分解 '+affected+' 帧（含边界受限）'
   }
   if(fitReport)status.textContent+=' · '+fitReport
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
   if(!trial)analyzeTrial(motion,source,plan()).next()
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
  const level=f.provenance.solve.level
  if(level>=3)probe.bind(trial,i)
  const b=f.simulation.motor
  const expanded=result.querySelector('.sectionLoad')?.open
  const title='<h3>个体回放 · '+(i+1)+' / '+rows.length+'　'+fmt(f.seconds,3)+' s</h3>'
  if(level<4){
   const next=document.createElement('button')
   next.textContent='同轨迹升级到 L'+(level+1)
   next.onclick=()=>{input('level').value=String(level+1);describe();compute(trial,true)}
   result.replaceChildren(next)
   result.insertAdjacentHTML('afterbegin',title)
   if(level>1)result.append(overview.node)
   if(level===1){
    const q=f.personalQ?.l
    const text=q?'左髋屈曲 '+fmt(q[0])+'° · 膝屈曲 '+fmt(q[2])+'° · 杠高 '+fmt(100*f.equipment.bar.position[1])+' cm':'左肘屈曲 '+fmt(f.angle)+'°'
    result.insertAdjacentHTML('beforeend','<p>'+text+'</p>')
   }
   if(f.error){const msg=document.createElement('p');msg.textContent=f.error;result.append(msg);return}
   if(level===2){
    const rows=f.simulation.inverse.rows
    const line=(k,s)=>{
     const r=rows[k+'_'+s]
     return r?'<tr><td>'+(s==='l'?'左':'右')+keys[k]+'</td><td>'+fmt(Math.hypot(...r.forceN))+'</td><td>'+fmt(Math.hypot(...r.momentNm))+'</td></tr>':''
    }
    result.insertAdjacentHTML('beforeend','<p>基础分配 · 三维模长，肌肉张力未求解</p><table><tr><th>关节</th><th>净力 N</th><th>净力矩 N·m</th></tr>'+
     Object.keys(keys).map(k=>line(k,'l')+line(k,'r')).join('')+'</table>')
   }
   if(level<3)return
  }
  if(!b){
   result.innerHTML=title+'<p></p>'
   result.append(overview.node)
   const x=f.issues.find(x=>x.impact==='invalid')
   result.querySelector('p').textContent=f.error+(x?.value==null?'':' · '+fmt(x.value,4)+' '+x.unit)
   return
  }
  const a=b[selected],inv=f.simulation.inverse
  const q=f.personalQ?.[selected],pair=inv.paired
  const peak=b.unmet>.1?b.ledger.filter(v=>v.axis!=='abdominalWall').reduce((x,y)=>Math.abs(x.error)>Math.abs(y.error)?x:y):null
  const labels={'socket-support':'关节盂支撑不足，肩反力仅供诊断','pressure-limited':'腹压受边界能力限制','drive-gap':'激活下限未满足','wall-work':'腹壁虚功未闭合','history-interrupted':'历史曾中断，后续疲劳仅供参考','grip-limit':'单手需求超限','couple-limit':'握杠力偶超限','activation-floor':'腹壁支撑或最低激活无法达到','v1-controls-unknown':'旧版轨迹未记录能力限制','scaling-range':'体型超出验证范围','path-domain':'路径超界'}
  const warning=f.issues.filter(x=>labels[x.code]).map(x=>labels[x.code]+(x.value==null?'':' '+fmt(x.value)+' / '+fmt(x.bound)+' '+x.unit))
  const peakHand=Math.max(0,...(inv.grip?.contacts??[]).filter(c=>c.id.startsWith('hand-')).map(c=>Math.hypot(...c.forceN)))
  const warn=[quality[i]==='conditional'?'本帧可解，但继承了先前部分解、肩部支撑不足或中断的状态。激活、疲劳与反力仅供条件比较。':'',f.provenance.migrated?'旧版本输入已按当前模型重算':'',
   inv.redistributed?(inv.redistributed==='both'?'掌面和足底':inv.redistributed==='hands'?'掌面':'足底')+'接触力与募集联合调整':'',
   f.outputs.tension==='experimental'?'实验估算':'仅供诊断 · 不报告完整反力',...new Set(warning),
   full?'单手需求峰值 '+fmt(peakHand)+' / '+fmt(f.personal.profile.gripN)+' N':'局部屈肘 · 肘前绕行与伸肘滑轮估算',
   q?'髋屈曲 '+fmt(q[0],2)+'° · 屈膝 '+fmt(q[2],2)+'°':'',
   q?.[0]>120&&q[0]<=155?'髋部扩展几何（实验范围）':'',
   pair&&Math.abs(pair.change)>.01?(pair.hands?'手':'足')+'部横向力修正 ΔFx '+fmt(pair.change*(selected==='l'?1:-1),1)+' N':'',
   pair?.preload>.01?'双手增载 '+fmt(pair.preload)+' N，杠片支撑 '+fmt(inv.plate.forceN[1])+' N':'',
   f.gripGap>.05?'手杠偏差 '+fmt(f.gripGap*100)+' cm，检查接触':'',f.edge?'端点单侧差分':'',a.limited.length?'路径超界或绕行分支不确定':'',
   peak?(peak.axis==='abdominalWall'?'腹壁虚功缺口 ':peak.axis+' 力矩缺口 ')+fmt(b.unmet,2)+' N·m，张力仅为部分解':''].filter(Boolean).join(' · ')
  const w=b.spine?.wall,d=b.diagnosis
  const cause={spine:'躯干静态无解',limb:'四肢静态无解',both:'躯干、四肢各自静态无解',cross:'分区可解，共用肌束后无解',
   dynamic:d?.dynamicPossible===false?'静态可解，当前动态范围无解':d?.dynamicPossible?'动态范围可解，检查残差分配':'静态可解，动态原因待核',unknown:'可行性求解未收敛'}
  const outside=b.bounds?.filter(v=>v.axis!=='abdominalWall'&&(v.gap>.1||v.axis===peak?.axis))??[]
  const diagnosis=(d?'<p><b>'+cause[d.cause]+'</b> · 固定本帧姿态和接触。参考模型的缺口无法判定本人力量不足。</p>':'')+
   (peak&&outside.length?'<table><tr><th>轴 · N·m</th><th>需求</th><th>单轴静态范围</th><th>越界</th></tr>'+
    outside.map(v=>'<tr><td>'+(v.axis==='abdominalWall'?'腹壁虚功':v.axis)+'</td><td>'+fmt(v.target)+'</td><td>'+fmt(v.min)+' 至 '+fmt(v.max)+'</td><td>'+fmt(v.gap,2)+'</td></tr>').join('')+'</table>':'')+
   (w?'<p>腹壁虚功 '+fmt(w.actual)+' / '+fmt(w.target)+' J（每单位横向应变，假设腹压 '+fmt(b.spine.air)+' kPa）</p>':'')
  const patches=Object.entries(inv.patches??{}).filter(([,p])=>p.loaded||p.change).map(([id,p])=>id+' · '+fmt(p.forceN[1])+' N'+(p.cop?' · 压心 z '+fmt(p.cop[2]*100)+' cm':'')+(p.marginN==null?'':' · 摩擦余量 '+fmt(p.marginN)+' N')+(p.change==='load'?' · 加载':p.change==='unload'?' · 卸载':'')).join('<br>')
  const vl=a.fibers?.vaslat,pt=a.patella
  const tissue=vl?'<p>股外侧肌 '+fmt(vl.forceN)+' N · 主动 '+fmt(vl.activeN)+' / 被动 '+fmt(vl.passiveN)+' N · 等长容量 '+fmt(vl.f0)+' N · 肌腱应变 '+fmt(100*vl.strain,2)+'%</p>'+
   (pt?.valid?'<p>股四头肌各束张力之和 '+fmt(pt.quadricepsN)+' N · 等效髌腱 '+fmt(pt.patellarN)+' N · 传力比 '+fmt(pt.ratio,3)+
    (f.outputs.reaction==='experimental'?' · 髌股合反力估算 '+fmt(pt.patellofemoralN)+' N':'')+'</p>':'<p>髌腱传力无法确定</p>'):''
  const info=detail(f,selected,result.querySelector('.tissueRead')?.open)
  const open=result.querySelector('.paths')?.open
  const drive=trial.controls?.drive
  const chosen=drive?.minimum?b.ledger.find(x=>x.axis===drive.axis||x.axis===selected+'.'+drive.axis)?.axis:null
  const axis=result.querySelector('select')?.value??chosen??peak?.axis??b.ledger[0].axis
  const upgrade=result.querySelector('button')
  result.innerHTML=title+(b.r?'<button data-switch>切换到'+(selected==='l'?'右':'左')+'侧</button>':'')+
   '<p>'+warn+'</p>'+diagnosis+info+sectionReport(b.spine,d?.regions)+'<table><tr><th>'+(selected==='l'?'左':'右')+'侧</th><th>净力 N</th><th>反力估算 N</th><th>力矩 N·m</th></tr>'+
   Object.entries(a.joints).map(([k,j])=>'<tr><td>'+keys[k]+'</td><td>'+fmt(Math.hypot(...j.net))+'</td><td>'+fmt(f.outputs.reaction==='experimental'?j.total:null)+'</td><td>'+fmt(Math.hypot(...inv.rows[k+'_'+selected].momentNm))+'</td></tr>').join('')+
   '</table><p>力矩取三维模长。反力含等效肌拉力，接触分配为模型假设。</p>'+tissue+'<details class="paths" '+(open?'open':'')+'><summary>肌肉路径与力臂</summary><select aria-label="力矩轴"></select><div></div></details>'
  if(patches)result.insertAdjacentHTML('beforeend','<details><summary>接触与支撑</summary><p>'+patches+'</p></details>')
  result.querySelector('h3').after(overview.node,probe.node)
  if(level===3)result.querySelector('h3').after(upgrade)
  if(expanded&&result.querySelector('.sectionLoad'))result.querySelector('.sectionLoad').open=true
  const swap=result.querySelector('[data-switch]')
  if(swap)swap.onclick=()=>{setSide(+(selected==='l'));draw()}
  const select=result.querySelector('select')
  for(const x of b.ledger.filter(r=>!r.axis.includes('.')||r.axis.startsWith(selected+'.')))select.add(new Option(x.axis==='abdominalWall'?'腹壁虚功':x.axis,x.axis))
  if(axis&&Array.from(select.options).some(o=>o.value===axis))select.value=axis
  select.onchange=()=>{
   const ledger=b.ledger.find(r=>r.axis===select.value)
   const u=ledger.axis==='abdominalWall'?' J':' N·m'
   select.nextElementSibling.innerHTML=activity(f.simulation.physiology?.axes[ledger.axis])+'<p>'+(ledger.axis==='abdominalWall'?'腹壁虚功 ':'肌束需求 ')+fmt(ledger.target)+u+(ledger.bearingNm?' · 偏心支撑 '+fmt(ledger.bearingNm,2)+u:'')+' · 残差 '+fmt(ledger.error,3)+u+' · 附着点为参考骨局部坐标或肩中心相对坐标，单位 mm。— 表示无独立路径。</p>'+
    ledger.terms.map(x=>{
     const id=x.id.replace(/^[lr]\./,''),pair=a.attachments?.[id],route=a.routing?.[id]
     const fiber=a.fibers?.[id],series=b.series?.[x.id]
     return '<div class="pathRead"><b>'+id+'</b>　'+(ledger.axis==='abdominalWall'?'单位应变长度变化 ':'力臂 ')+fmt(x.arm*1000,2)+' · 长 '+fmt(x.length*1000)+
      (fiber?'<br>主动 '+fmt(fiber.activeN)+' / 被动 '+fmt(fiber.passiveN)+' N · 纤维速度 '+fmt(fiber.velocity,3)+' m/s · 肌腱应变 '+fmt(fiber.strain*100,2)+'%':'')+
      (series?'<br>等效肌腱应变 '+fmt(series.strain*100,2)+'% · 储能 '+fmt(series.joules,3)+' J（估算）':'')+
      (route?'<br>绕行面合力 '+route.wraps.map(w=>w.id+' '+fmt(Math.hypot(...w.forceN),1)+' N').join(' · '):'')+
      (pair?'<br>'+pair.map(([bone,...xyz])=>bone+' ('+xyz.map(v=>fmt(v*1000)).join(', ')+')').join(' → '):'')+'</div>'
    }).join('')
  }
  select.onchange()
 }
 function setSide(side){
  const next=side?'r':'l'
  if(next===selected)return
  selected=next;last=null
  onSide?.(side)
 }
 return {clear,side:setSide,series:()=>series,load:()=>trial.loadKg,
  solveMuscles(){
   if(plan().level<3){input('level').value='3';describe()}
   compute()
  },
  duration:()=>rows?rows.at(-1).seconds-rows[0].seconds:undefined,
  seek:(t,d)=>rows?.[Math.min(rows.length-1,Math.max(0,index(t)+d))]?.t,
  read(t){
   if(!rows)return
   const i=index(t),f=rows[i]
   if(f!==last){show(f,i);last=f}
   return f
  }}
}
