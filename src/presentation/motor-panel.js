import {runCycle} from '../simulation/motor-cycle.js'
import {levels} from '../biomechanics/human/column.js'
import {forceTint} from '../render/palette.js'
const fmt=(x,n=0)=>Number.isFinite(x)?(Math.abs(x)<.5*10**-n?0:x).toFixed(n):'—'
const keys={thigh:'髋',shin:'膝',foot:'踝',upper_arm:'肩',forearm:'肘',hand:'腕'}
export function motorPanel({$,motion,model,signal,pause,draw,jump}){
 const id=motion.id,bench=id==='bench',pull=id.includes('deadlift')
 const title=bench?'卧推粘滞点':pull?'硬拉突然弯腰':'深蹲底部反弹'
 const root=$('#loadsPanel'),box=document.createElement('details')
 box.className='motorLab'
 box.innerHTML=`<style>
 .motorLab{padding:10px 12px;border:1px solid #ff874755;border-radius:12px;font-size:13px;line-height:1.6;margin:10px 0;font-variant-numeric:tabular-nums}
 .motorLab summary{cursor:pointer}.motorLab strong,.motorLab output{color:var(--warm,#ff8b4b)}
 .motorLab .motorControls{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:9px 0}
 .motorLab .motorText{white-space:pre-line}.motorLab table{width:100%;font-size:12px;text-align:right}
 .motorLab td:first-child,.motorLab th:first-child{text-align:left}.motorLab td{border-bottom:1px solid #8882;padding:4px 0}
 .motorLab td+td,.motorLab th+th{padding-left:6px;white-space:nowrap}
 .motorLab tr[data-pick]{cursor:pointer}.motorLab tr[data-pick]:hover,.motorLab tr.chosen{color:var(--warm,#ff8b4b);background:#ff8b4b12}
 #loadsPanel.motorActive>:not(.motorLab):not(.inspectTitle):not(.idPanel),body:has(.motorActive) #compareGraph{display:none!important}
 </style>
 <summary><strong>全身动态联动</strong>　${title}</summary>
 <div class="motorControls"><select aria-label="动态情景"><option>${title}</option><option>${pull?'不设腹压骤降':bench?'常规推起':'底部暂停'}</option></select>
 <label><input type="checkbox" checked> 肌束疲劳</label><label><input type="checkbox"> 代偿搜索</label></div>
 <div class="motorControls"><button>计算并回放</button><button hidden>退出</button><output aria-live="polite"></output></div>
 <div class="motorResult" hidden>
 <div class="motorText"></div>
 <div class="motorControls"><select aria-label="动态肌肉侧别"><option value="l">左侧</option><option value="r">右侧</option></select>
 <select aria-label="动态椎间节段">${levels.map(x=>'<option>'+x+'</option>').join('')}</select></div>
 <div class="motorText"></div>
 <details><summary>关节净力与估算反力 · N</summary><table></table></details>
 <table></table></div>
 <small>实验模式 · 4 秒 / 101 帧。按当前姿势和重量重算，拖动主时间轴查看，点击肌群可定位标注。热图显示组内最高激活，灰色区域未估算。未平衡的分量仅用于排错。</small>
 <details><summary>范围与假设</summary>躯干按双侧合力的一半显示。椎间反力取矢状面，关节反力按肌肉作用线估算，下肢用肢段轴近似。胸椎上段缺少部分屈曲力臂。反弹与粘滞使用指定节奏，硬拉沿用腹压事件和初始疲劳。代偿逐一比较相邻姿势的整次动作，评分计入激活、疲劳与缺失力矩。原有静载和独立扰动实验请退出后查看。实测核对范围为徒手深蹲总竖向地反力。</details>`
 $('#axisBox').after(box)
 const [which,side,level]=box.querySelectorAll('select'),[fatigue,search]=box.querySelectorAll('input')
 const [start,exit]=box.querySelectorAll('button'),status=box.querySelector('output')
 const result=box.querySelector('.motorResult'),[summary,detail]=box.querySelectorAll('.motorText')
 const [jointTable,muscleTable]=box.querySelectorAll('table')
 let current,session,job=0,signature
 let selected=bench?'pectoralis_major_sternocostal':'glute'
 muscleTable.onclick=e=>{
  const hit=e.target.closest('tr[data-pick]')
  if(hit){selected=hit.dataset.pick;draw()}
 }
 function clear(){
  job++;session=null;signature=null;result.hidden=true;exit.hidden=true
  start.disabled=false;status.textContent='';root.classList.remove('motorActive')
 }
 function stop(){clear();draw()}
 for(const el of [which,search,fatigue])el.onchange=stop
 side.onchange=level.onchange=()=>draw()
 exit.onclick=stop
 box.ontoggle=()=>{if(!box.open&&signature)stop()}
 start.onclick=async()=>{
  pause();clear()
  const {p,o,key}=current
  const token=job
  signature=key;exit.hidden=false;start.disabled=true
  const cancelled=()=>token!==job||signal?.aborted
  try{
   const data=await runCycle(model,motion,p,{...o,fatigue:fatigue.checked},!which.selectedIndex,search.checked,cancelled,
    v=>{status.textContent='计算中 '+fmt(100*v)+'%'})
   if(!data||cancelled())return
   session=data;status.textContent=data.label
   root.classList.add('motorActive');result.hidden=false;start.disabled=false
   jump(bench ? .74 : pull ? .20 : .50);draw()
  }catch(e){if(!cancelled()){clear();status.textContent='未完成 · '+e.message}}
 }
 function read(p,t,o){
  const key=JSON.stringify([p,o])
  current={p,o,key}
  if(signature&&(signature!==key||root.hidden))clear()
  if(!session)return null
  const i=Math.round(t*100),frames=session.frames,f=frames[i]
  const {motor:b,inverse:d}=f.simulation
  const w=b.spine,s=side.value,a=b[s],r=w.discs[level.selectedIndex]
  const speed=i&&i<100?(frames[i+1].equipment.bar.position[1]-frames[i-1].equipment.bar.position[1])/.08:0
  const text=[fmt(.04*i,2)+' s　'+f.equipment.bar.massKg+' kg　杠速 '+fmt(speed,2)+' m/s',
   '支撑 ↑ '+fmt(d.aggregate.forceN[1])+' N　杠铃需求 ↑ '+fmt(d.needs.at(-1).forceN[1])+' N',
   '腹压 '+fmt(w.air,1)+' kPa'+(pull?'　附加腰屈 '+fmt(w.extra,1)+'°':''),
   '最大未平衡力矩 '+fmt(b.unmet,2)+' N·m'+(b.unmet>.1?' · 部分未闭合':'')]
  if(pull)text.push(Math.abs(b.gripMargin)<.05?'单手握力处于上限附近':
   b.gripMargin<0?'单手握力超限 '+fmt(-b.gripMargin,1)+' N · 按未脱手估算':'单手握力余量 '+fmt(b.gripMargin,1)+' N')
  if(search.checked)text.push('比较 '+session.attempts+' 组，排除 '+session.rejected+' 组 · 评分 '+fmt(session.baseline,1)+' → '+fmt(session.score,1))
  summary.textContent=text.join('\n')
  detail.textContent=['伸展需求 '+fmt(r.moment,1)+' N·m　缺口 '+fmt(r.error,2),
   '肌肉 '+fmt(r.muscle,1)+'　被动 '+fmt(r.passive,1)+'　腹压 '+fmt(r.pressure,1),
   Math.abs(r.error)>.1?'本节段未平衡，反力暂不报告':'压缩 '+fmt(r.compression)+' N　剪切 '+fmt(r.shear)+' N',
   r.stress&&Math.abs(r.error)<=.1?'前 / 后区 '+fmt(r.stress.front,2)+' / '+fmt(r.stress.rear,2)+' MPa':'',
   '本侧缺口 N·m　下肢 '+fmt(a.deficits.leg,1)+'　肩肘 '+fmt(a.deficits.arm,1)+'　腕 '+fmt(a.deficits.wrist,1),
   a.limited.length?'下肢部分角度使用采样边界':''].join('\n')
  jointTable.innerHTML='<tr><th>关节</th><th>净力</th><th>反力</th></tr>'+Object.entries(a.joints).map(([k,j])=>
   '<tr><td>'+keys[k]+'</td><td>'+fmt(Math.hypot(...j.net))+'</td><td>'+(a.deficits[k==='hand'?'wrist':['upper_arm','forearm'].includes(k)?'arm':'leg']>.1?'—':fmt(j.total))+'</td></tr>').join('')
  const row=g=>'<tr'+(g.id?' data-pick="'+g.id+'" class="'+(selected===g.id?'chosen':'')+'"':'')+'><td>'+g.label+'</td><td>'+fmt(g.sum)+'</td><td>'+fmt(100*g.activation)+'%</td><td>'+fmt(100*g.fatigue,1)+'%</td></tr>'
  const ordered=bench?[...a.names.slice(19),...w.names,...a.names.slice(0,19)]:[...a.names.slice(0,5),...w.names,...a.names.slice(5)]
  muscleTable.innerHTML='<tr><th>肌群</th><th>张力 N</th><th>激活</th><th>疲劳</th></tr>'+ordered.map(row).join('')
  const chosen=ordered.find(g=>g.id===selected)
  f.motorMark=chosen?{name:(s==='l'?'左':'右')+' · '+chosen.label,side:s,mesh:chosen.meshes[0],
   meshes:chosen.meshes,text:fmt(chosen.sum,1)+' N',ratio:0}:null
  const core=w.gas.active
  muscleTable.insertAdjacentHTML('beforeend','<tr><td>腹横肌等效</td><td>'+fmt(core[0]/2)+'</td><td>'+fmt(core[0]/48)+'%</td><td>—</td></tr><tr><td>膈肌整组</td><td>'+fmt(core[1])+'</td><td>'+fmt(core[1]/7.1)+'%</td><td>—</td></tr>')
  f.tensionColorsBySide={}
  f.muscleView='missing'
  for(const k of ['l','r']){
   const colors=f.tensionColorsBySide[k]={}
   colors.transversus_abdominis=forceTint(core[0]/4800)
   colors.diaphragm=forceTint(core[1]/710)
   for(const g of [...b[k].names,...w.names])for(const mesh of g.meshes)colors[mesh]=forceTint(g.activation)
  }
  return f
 }
 return {read,clear}
}
