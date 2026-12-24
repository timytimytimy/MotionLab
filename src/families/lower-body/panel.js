import {stackPanel} from './core-panel.js'
import {compensationPanel} from '../../presentation/compensation.js'
import {liftPlan} from './compensation.js'
import {mountInspector,mountMuscles,comparisonHeader,comparisonRow,drawRow} from '../../presentation/inspector.js'
import {massKg} from './support.js'
import {mountAnnotations} from '../../presentation/annotations.js'
import {neutral,forceTint,deltaTint} from '../../render/palette.js'
import {mountLayers} from '../../presentation/layers.js'
import {compareValues} from '../../presentation/difference.js'
import {groups as legs,bundles as legNames,readExtra as readLegs,matchStrength} from './recruit.js'

const fmt=v=>Number.isFinite(v)?v.toFixed(1):'—'

const axes={hip_flexion:'屈髋',hip_adduction:'髋内收外展',knee_angle:'屈膝',ankle_angle:'踝角'}
export function musclePanel(ctx,model,select,getSide,setSide,getMode,setMode,paint,getMetric,view){
 const {$,all,draw,active,motion}=ctx
 const upper=motion.display.upper??[],groups=[...legs,...upper],bundles=[...legNames,...upper.map(g=>g.names)]
 const allMuscles=new Set(groups.flatMap(g=>g.meshes))
 const readExtra=upper.length?motion.readExtra:readLegs
 const initial=()=>model.local?.canCouple&&motion.display.defaultCoupling?
  {...readExtra({}),coupling:motion.display.defaultCoupling}:readExtra({})
 let settings=initial(),chosen=0,solo=false
 const anatomy=mountLayers(ctx,$('#layers'),$('#layerPanel'),()=>{paint();draw()})
 const inspector=mountInspector(ctx,anatomy,{extra:()=>settings,onLayout(on){
   const balance=$('#balanceBlock')
   if(on)$('#loadSupplement').append(balance)
   else $('#presetHint').after(balance)
 }})
 $('#fixedLoad').textContent='杠铃 '+massKg+' kg'
 $('#basisNote').textContent='单侧静载估算，外力矩不代表关节压力'
 const pull=motion.display.pull
 let contactRead
 if(motion.display.pull){
  $('#balanceBlock h3').textContent='足底支撑'
  $('#balanceBlock .row small').textContent='人体 75.34 kg + 杠铃 100 kg'
  $('#balanceBlock th').textContent='力矩 · N·m'
  $('#balanceBlock > small').textContent='外力矩为矢状面绝对值。净需求沿关节轴投影，正值表示伸膝或髋内收。'
  contactRead=document.createElement('small')
  contactRead.style.cssText='display:block;line-height:1.6;margin:8px 0'
  $('#muscleCompare').before(contactRead)
 }
 const scale=ctx.motion.display.forcePerBundle
 const strength=$('#strength'),region=$('#legLimitRegion'),limb=$('#legLimitSide'),limit=$('#legLimit')
 const details=$('#muscleDetails')
 for(let n=8;n<=20;n++)strength.add(new Option(n/10+'× · 参考 '+n*10+' kg',String(n/10)))
 for(const g of legs)region.add(new Option(g.label,g.id))
 let column,coupled
 if(upper.length){
  const el=document.createElement('section')
  if(!pull)el.className='regular-upper'
  el.style.cssText='padding:8px 0;border-bottom:1px solid currentColor;font-size:12px;line-height:1.55'
  if(!pull)el.innerHTML='<div class="row"><strong>上身实验</strong><span class="grow"></span><select id="abP" aria-label="起始腹压"><option value="12">腹压 12 kPa</option><option value="6">腹压 6 kPa</option></select><select id="handF" aria-label="每手对杠的竖向力"><option value="0">稳杠 0 N</option><option value="-24.525">下拉 24.5 N</option><option value="5">上托 5 N</option><option value="24.525">上托 24.5 N</option></select></div><div id="trunkNote"></div>'
  $('#muscleCompare').before(el)
  if(pull){
   el.innerHTML='<div class="row" style="flex-wrap:wrap;gap:6px"><strong>双正握</strong><span class="grow"></span><select id="abP" aria-label="目标腹压"><option value="6">腹压 6 kPa</option><option value="12">腹压 12 kPa</option><option value="16">腹压 16 kPa</option></select><select id="gripCap" aria-label="单手承重上限"><option value="400">单手限 400 N</option><option value="550">单手限 550 N</option><option value="700">单手限 700 N</option><option value="1000">助力带 1000 N</option></select></div><div id="trunkNote" style="white-space:pre-line;margin:6px 0"></div>'
   $('#abP').onchange=$('#gripCap').onchange=()=>{restore({...settings,pressure:+$('#abP').value,gripLimit:+$('#gripCap').value});draw()}
  }else{
  coupled=motion.display.mountCoupling(el,model,motion,coupling=>{restore({...settings,coupling});draw()})
  motion.display.perturb(el)
  $('#abP').onchange=$('#handF').onchange=()=>{restore({...settings,pressure:+$('#abP').value,hand:+$('#handF').value});draw()}
  }
 }
 function restore(extra){
  settings={...(pull?{pressure:12,gripLimit:550}:upper.length?{pressure:12,hand:0}:{}),...readExtra({recruitment:extra})}
  if(pull){$('#abP').value=settings.pressure;$('#gripCap').value=settings.gripLimit}
  else if(upper.length){coupled.restore(settings.coupling);$('#abP').value=settings.pressure;$('#handF').value=settings.hand}
  column?.restore(settings)
  if(pull){
   const kg=settings.kg??100
   $('#fixedLoad').textContent='杠铃 '+kg+' kg'
   $('#balanceBlock .row small').textContent='人体 75.34 kg + 杠铃 '+kg+' kg'
  }
  strength.value=settings.power;region.value=settings.region;limb.value=settings.limb;limit.value=settings.limit
  $('#ability').textContent=settings.limit+'%'
  limit.style.setProperty('--v',(settings.limit-40)/.6+'%')
 }
 restore(settings)
 const planView=compensationPanel({
  host:$('#effortLab'),signal:ctx.signal,pause:ctx.pause,title:pull?'离地':'深蹲底部',
  modes:[['core','核心能力下降'],['quad','股四头肌受限'],['custom','当前发力限制']],
  labels:['躯干前倾 °','杠距 cm','足压距踝 cm','腹压 kPa','背伸需求 %','竖脊肌 N','股四 N','臀大肌 N'],
  note:mode=>(mode==='core'?(pull?'腹压设为 6 kPa，背伸能力保留 80%。':'三项腹部驱动减半，最低 0.2，背伸能力保留 50%。'):
   mode==='quad'?'双侧股四头肌能力保留 60%。':'保留当前发力设置，对照无限制姿态。')+
   (pull?'固定站距和杠距，调整髋高与膝前移。':'固定下蹲深度和足位，调整小腿前倾与杠距。')+
   '仅检查当前实验帧，按激活与姿态改变量排序。表内张力取左侧。实验始终固定力量。',
  describe:({pose:p})=>pull?'髋高 '+p.hip+' cm · 膝前移 '+p.kneeStart+' mm':'小腿 '+p.shin+'° · 杠距 '+p.balance+' cm',
  search:({p,options},...args)=>liftPlan(motion,model,p,options,...args),
  capacity:on=>{restore({...settings,fixedCapacity:on,backLimit:on?settings.backLimit:100});draw()},
  apply:(candidate,original)=>{
   restore(candidate?.settings??original.options)
   ctx.edit(p=>Object.assign(p,candidate?.pose??original.p))
   ctx.jump(pull?motion.start:.5)
  }
 })
 strength.onchange=region.onchange=limb.onchange=limit.oninput=()=>{
  restore({...settings,power:+strength.value,region:region.value,limb:limb.value,limit:+limit.value})
  draw()
 }
 const metrics=groups.map((g,index)=>({id:'force-'+g.id,label:g.label,unit:' N',index}))
 const byId=new Map(groups.map((g,i)=>[g.id,metrics[i]]))
 // Multifidus has a force estimate but no separately selectable mesh.
 const regions=motion.display.inspector.regions.map(r=>!pull&&r.keys.includes('erector_spinae')?
  {...r,keys:[...r.keys,'multifidus']}:r)
 const list=mountMuscles($,regions,
   id=>({title:id==='multifidus'?'多裂肌':byId.get(id).label}),id=>select(byId.get(id)))
 if(upper.length&&!pull){
  list.rows.multifidus.disabled=true
 }
 function choose(index){
  chosen=index
  list.reveal(groups[index].id)
  if(getMode()==='bones')setMode('muscles')
  paint()
 }
 comparisonHeader($('#jointRows'))
 const joints=motion.display.metrics.filter(m=>m.unit.trim()==='N·m').map(m=>({
   metric:m,row:comparisonRow($('#jointRows'),m.id,m.label,()=>select(m))
 }))
 for(const b of all('[data-arm]'))b.onclick=()=>{setSide(b.dataset.arm);draw()}
 $('#heatDetails').onclick=()=>{details.hidden=!details.hidden;draw()}
 $('#heatOnly').onclick=()=>{
  solo=!solo
  if(getMode()==='bones')setMode('muscles')
  if(solo)select(metrics[chosen])
  else {paint();draw()}
 }
 function baseline(p){
  const ref=inspector.baseline
  if(ref.id==='snapshot')return {p:ref.p,options:{...ref.extra,power:settings.power}}
  if(pull&&ref.id!=='unlimited')return {p:ref.p,options:{...settings,collapse:false,backLimit:100,pressure:12,gripLimit:settings.column?settings.gripLimit:550,limit:100}}
  if(upper.length&&ref.id!=='unlimited')return {p:ref.p,options:{...settings,backLimit:100,pressure:12,hand:0,coupling:settings.coupling?motion.display.defaultCoupling:undefined,limit:100}}
  return {p:ref.id==='unlimited'?p:ref.p,options:{...settings,backLimit:100,limit:100}}
 }
 function layers(view,mode){
  const target=groups[chosen].meshes
  anatomy.apply(view,{mode,targets:target,solo,visible:solo?new Set(target):mode==='focus'?allMuscles:null})
 }
 const stack=upper.length?stackPanel(ctx,view):null
 const discs=motion.display.discPanel?.(ctx,select)
 column=motion.display.columnPanel?.(ctx,restore)
 column?.restore(settings)
 let saved
 const replay=motion.display.mountFree?.(ctx,model,()=>{
  saved={diff:inspector.diff,atlas:anatomy.atlas,mode:getMode(),solo}
  solo=false;setMode('muscles');inspector.setDiff(true);paint()
 },()=>{
  if(!saved)return
  solo=saved.solo;setMode(saved.mode);inspector.setDiff(saved.diff)
  if(saved.atlas)$('#atlasColor').click()
  saved=null;paint()
 })
 function update(frame,p,t,trial){
  stack?.update(frame,settings,trial,inspector.open)
  const diff=inspector.diff
  const side=getSide(),baselineData=baseline(p)
  planView(p,settings,settings.fixedCapacity)
  const now=frame.simulation.recruitment
  const refs={}
  frame.muscleView=anatomy.colorMode(diff)
  inspector.update(p,frame,getMode()!=='bones')
  frame.tensionColorsBySide={}
  for(const s of ['l','r']){
   const a=now[s],b=refs[s]=trial?.initial.result??model.muscleAt(baselineData.p,t,s,baselineData.options)
   const colors=frame.tensionColorsBySide[s]={}
   for(const g of groups){
    g.meshes.forEach((mesh,j)=>{
     if(legs.includes(g)&&(!a.y||diff&&!b.y)){colors[mesh]=neutral;return}
     const indices=g.meshes.length===1||g.indices.length===1?g.indices:[g.indices[j]]
     const value=(r,i)=>i<legNames.length?r.y[i]:r.upperForces?.[i-legNames.length]
     const sum=r=>indices.reduce((v,i)=>v+value(r,i),0)
     if(indices.some(i=>value(a,i)==null||diff&&value(b,i)==null)){colors[mesh]=neutral;return}
     const force=sum(a)
     colors[mesh]=diff?deltaTint(compareValues(force,sum(b),'N').ratio):forceTint(force/(scale*indices.length))
    })
   }
  }
  const gain=matchStrength(now.l,now.r,refs.l,refs.r)
  const a=now[side],b=refs[side]
  if(pull){
   column?.update(a.pull,settings.column&&settings.collapse?model.muscleAt(p,t,side,{...settings,loss:0,onlyUpper:true}).pull:null)
   discs(p,a.pull,b.pull,getMetric(),a,b)
   const k=a.pull,tag=$('#trunkNote')
   tag.style.color=k.gripOk&&!a.upperError?'':'var(--warm)'
   tag.textContent=[
    '每手承重 '+fmt(k.hand)+' N · '+(k.gripOk?'余量 ':'超限 ')+fmt(Math.abs(k.gripMargin))+' N'+(k.gripOk?'':' · 仅显示所需张力'),
    '腕 '+fmt(k.wrist)+' · 肘 '+fmt(Math.abs(k.elbow))+' · 肩 '+fmt(k.shoulder)+' N·m（单侧）',
    '胸段 '+fmt(k.thoracic)+' · 腰骶 '+fmt(k.lumbar)+' N·m（合计）',
    '腹压 '+fmt(k.air.pressure)+' kPa · '+(a.upperError??(k.adapted?'上身已适配负重':'上身平衡'))+
    (b.upperError?' · 基准'+b.upperError:'')+(b.pull.gripOk?'':' · 基准握力超限')
   ].join('\n')
  }else if(upper.length){
   drawRow(list.rows.multifidus,a.mf,b.mf,'N',false)
   const status=a.upperError==='boundary'?'接触或腹压约束未满足':
    a.upperError==='capacity'?'躯干力量不足':
    a.hasArm?(a.link?'对称接触平衡':'左右对称'):
    a.upperError||settings.hand===24.525?'肩臂无可行解':'肩臂超出握距或姿态范围'
   const basis=inspector.baseline.id==='snapshot'?'已保存基准':inspector.baseline.id==='unlimited'?'同姿态基准':
    settings.coupling?'基准采用默认联合参数':'基准 12 kPa / 稳杠'
   $('#trunkNote').textContent=[a.upperSource||'当前姿态无解',status,basis].join(' · ')
  }
  if(contactRead){
   const {plateN,along,shear}=frame.contact
   const force=frame.support[side].contacts[0].forceN[1]
   const knee=frame.metrics[side].kneeExtension
   contactRead.textContent=(plateN>.01?'杠片触地 · 地面分担 '+fmt(plateN)+' N':'双手承重 '+frame.equipment.bar.massKg+' kg')+
    ' · '+(side==='l'?'左':'右')+'脚垂直力 '+fmt(force)+' N · 内向力 '+fmt(shear)+' N · 足底压力中心距踝 '+fmt(100*along)+' cm · '+(knee>=0?'伸膝':'屈膝')+'需求 '+fmt(Math.abs(knee))+' N·m'
   const z=frame.metrics.systemZ
   const mm=10*(z-model.measure(p,motion.start,settings).systemZ)
   contactRead.textContent+=' · 人杠合重心距踝 '+fmt(z)+' cm · 相对离地时'+(Math.abs(mm)<.05?'偏移 <0.1':(mm>0?'前移 ':'后移 ')+fmt(Math.abs(mm)))+' mm'
   $('#basisNote').textContent=(a.engine??'本机求解')+' · 含分段自重，足底力为准静态估算'
  }
  if(!pull){
   const foot=frame.support[side].contacts[0]
   const mm=1000*foot.point[2]
   $('#basisNote').textContent=(side==='l'?'左':'右')+'脚 '+fmt(foot.forceN[1])+' N · 压力中心在踝'+(mm>=0?'前':'后')+fmt(Math.abs(mm))+' mm · 含自重'
  }
  const report=frame.simulation.report
  if(settings.fixedCapacity)$('#trunkNote').textContent+=' · 固定力量'+(settings.backLimit<100?' · 背伸上限 '+settings.backLimit+'%':'')
  if(report.coverage==='partial')$('#trunkNote').textContent+=' · 部分数据缺失'
  if(report.feasibility==='infeasible')$('#trunkNote').textContent+=' · 当前约束不可行'
  if(coupled&&!trial)coupled.render(p,a)
  if(trial)$('#basisNote').textContent+=' · 含惯性 · 与底部初始帧对比'
  const affected=[...new Set([...a.limited,...b.limited])].map(k=>axes[k])
  const state=$('#quality')
  state.hidden=!(affected.length||a.error||b.error||gain>1)
  const reason=r=>r.error==='capacity'?'手动降力后无可行解':'求解未收敛'
  state.textContent=(a.error?'当前 · '+reason(a):b.error?'基准 · '+reason(b):'主动张力估算 · '+(trial?1:settings.power)+'×'+(gain>1?' · 已适配负重':''))+
    (affected.length?' · '+affected.join('、')+'边界近似':'')
  active('[data-arm]',button=>button.dataset.arm===side)
  $('#heatOnly').setAttribute('aria-pressed',String(solo))
  $('#heatOnly').textContent=solo?'返回':'单看'
  $('#tensionUnit').textContent=(side==='l'?'左':'右')+' · N · 本机估算'
  $('#effortSummary').textContent=settings.limit===100?'无限制':groups.find(g=>g.id===settings.region)?.label+' '+settings.limit+'%'
  const selected=getMetric()
  groups.forEach((g,i)=>drawRow(list.rows[g.id],a.sums?.[i],b.sums?.[i],'N',selected===metrics[i]))
  const baseMetrics={discs:b.pull?.discs,metrics:trial?.initial.metrics??model.measure(baselineData.p,t,baselineData.options)}
  for(const {metric,row} of joints)
    drawRow(row,metric.read(frame,side),metric.read(baseMetrics,side),'N·m',selected===metric)
  if(!details.hidden){
   const g=groups[chosen]
   details.innerHTML='<strong>'+g.label+(chosen>=legs.length?' · 分组主动张力</strong>':' · 各束主动张力</strong>')+g.indices.map(i=>
    '<div>'+bundles[i]+'<span>'+fmt(i<legNames.length?a.y?.[i]:a.upperForces?.[i-legNames.length])+' N</span></div>').join('')+
    (chosen<legs.length&&a.x?'<div>单侧最高激活<span>'+fmt(100*Math.max(...a.x))+'%</span></div>':'')+
    (chosen<legs.length&&a.passive?'<div>被动张力合计<span>'+fmt(g.indices.reduce((sum,i)=>sum+a.passive[i],0))+' N</span></div>':'')+
    (pull&&chosen>=legs.length?'<small>双正握，左右镜像。按每组 1100 N 着色。上身仅估算主动张力，腹横肌为半侧环向等效力。局部降力只影响下肢。握力超限时不预测滑杠。</small>':chosen>=legs.length?'<small>对称模型，按每组 1100 N 着色。固定力量时同步约束背伸与肩臂，局部降力只影响下肢。腰腹含自重，联合模式计入杠背接触。</small>':'<small>颜色按每束 '+scale+' N 的固定标尺显示，白色肌腱不参与着色。含分段自重和足底反力，'+(trial?'计入惯性':'不含惯性')+'。</small>')
  }
  return {a,b,baselineData,baseMetrics}
 }
 // Compute only half the cycle for these reversible motions. Cache by input,
 // never by progress; chart scrubbing always uses a fresh equilibrium.
 const cache=new Map()
 function trajectory(p,side,options,index){
  const skipUpper=index<legs.length
  const key=JSON.stringify([p,side,options,skipUpper])
  if(!cache.has(key)){
   const samples=Array.from({length:options.collapse?101:51},(_,i)=>model.muscleAt(p,i/100,side,{...options,skipUpper,onlyUpper:pull&&!skipUpper}).sums)
   if(cache.size>=6)cache.delete(cache.keys().next().value)
   cache.set(key,options.collapse?samples:samples.concat(samples.slice(0,-1).reverse()))
  }
  return cache.get(key).map(s=>s?.[index]??null)
 }
 const annotate=mountAnnotations($('#annotations'))
 function projectLabel(view,frame,project,w,h,hidden){
  if(frame.simulation.motor){
   const mark=frame.motorMark
   return annotate(!mark||hidden||getMode()==='bones'?[]:[mark],[mark?.side],project,w,h,view.layers.anchor)
  }
  const side=getSide(),g=groups[chosen],result=frame.simulation.recruitment[side]
  const marks=hidden||getMode()==='bones'?[]:[{
    name:(side==='l'?'左':'右')+' · '+g.label,meshes:g.meshes,text:fmt(result.sums?.[chosen])+' N'
  }]
  annotate(marks,[side],project,w,h,view.layers.anchor)
 }
 return {metrics,replay,update,choose,layers,restore,trajectory,projectLabel,
  get open(){return inspector.open},
  ready(){inspector.layout(true);draw()},
  options:()=>inspector.open?(stack?.options(settings)??settings):settings,extras:()=>({recruitment:{...settings}}),
  unSolo(){solo=false},
  reset(){
   stack?.reset();replay?.reset();anatomy.reset();inspector.reset();restore(initial());chosen=0;solo=false;list.reset()
   details.hidden=true;$('#effortLab').open=false
  }}
}
