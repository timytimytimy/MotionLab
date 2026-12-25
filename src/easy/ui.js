import {observations} from './observations.js'
import {Vector3} from 'three'
import {muscleSections} from '../core/muscle-groups.js'
import {displayTint} from './colors.js'
import {compileHuman} from '../simulation/contract.js'
import {trialRunner} from '../presentation/trial-runner.js'
import {library,reference,loadKg,parameters,cases} from './scenarios.js'
import {samples,compress,trialFor,indexAt,gapEvents} from './data.js'

const icons={
 check:'M4 12l5 5L20 6',
 info:'M12 21a9 9 0 1 0 0-18 9 9 0 1 0 0 18M12 11v5m0-9v.5',
 tune:'M3 7h5m4 0h9M3 17h9m4 0h5M8 5v4h4V5zM12 15v4h4v-4z',
 cube:'M12 2l9 5v10l-9 5-9-5V7L12 2ZM3 7l9 5 9-5m-9 5v10',
 group:'M4 4h6v6H4zm10 0h6v6h-6zM4 14h6v6H4zm10 0h6v6h-6z'
}
const icon=(key,size=18)=>'<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[key]+'"/></svg>'
export function modeControl(mode,change){
 const div=document.createElement('div')
 div.className='mlModes'
 div.setAttribute('role','group')
 div.setAttribute('aria-label','操作模式')
 for(const k of ['easy','pro']){
  const b=document.createElement('button')
  b.innerHTML=icon(k==='easy'?'group':'tune',15)+(k==='easy'?'Easy':'Pro')
  b.setAttribute('aria-pressed',k===mode)
  b.title=k==='easy'?'简易模式':'专家模式'
  b.onclick=()=>{
   if(k===mode)return
   change(k)
   mode=k
   for(const el of div.children)el.setAttribute('aria-pressed',el===b)
  }
  div.append(b)
 }
 return div
}

const button=(value,label)=>'<button data-value="'+value+'">'+label+'</button>'
const cache=new Map()
const firstTime=(m,s)=>s.at??(m.id.includes('deadlift')?.1:.5)
const numbers=new Intl.NumberFormat('en-US',{maximumFractionDigits:1})
const fixed=x=>x==null?'—':numbers.format(x)
export function mountEasy({motion:m,stage,signal,states,pause,jump,draw,progress}){
 const id=m.id,arm=id==='elbow-demo',bench=id==='bench'
 const categories=library[id],all=cases(id)
 const memo=states.get(id)??{}
 let chosen=memo.chosen??false
 let scene=all.find(s=>s.id===memo.scene)??all[1]
 let side=memo.side??0,baseView=false,guide=false,absolute=memo.absolute??true,selected=-1
 const expanded=new Set(memo.expanded)
 let active=false
 let category=categories.findIndex(([,list])=>list.some(s=>s.id===scene.id))
 const $=s=>document.querySelector(s)
 const press=(selector,value)=>document.querySelectorAll(selector+' button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.value===String(value)))
 let refScene=all.find(v=>v.id===memo.ref&&v!==scene)??all[0]
 let staticParams=parameters(m,refScene)
 let current=parameters(m,scene),data={...cache.get(id)},pending,rows=[],proKey
 const panel=document.createElement('section')
 panel.className='ezPanel'
 panel.setAttribute('aria-label','动作场景与张力对照')
 panel.innerHTML=`
   <div class="ezBlock">
    <div class="ezHeading"><h2>动作选择</h2><button class="ezHelp" aria-label="查看模拟说明">${icon('info',20)}</button></div>
    <div class="ezTabs ezSegment" role="group" aria-label="场景分类" ${categories.length===1?'hidden':''}>${categories.map(([label],i)=>button(i,label)).join('')}</div>
    <div class="ezChoices" role="group" aria-label="动作场景"></div>
    <p class="ezNote"></p>
    <div class="ezActions"><button class="ezGuide" aria-pressed="false">${icon('cube',15)}参考线</button><button class="ezReset">回到观察帧</button><span>${loadKg(id)} kg</span></div>
   </div>
   <div class="ezBlock ezReport">
    <div class="ezHeading"><h2>肌肉张力 <small>N</small></h2><div class="ezSide ezSegment" role="group" aria-label="身体侧别" ${arm?'hidden':''}>${button(0,'左侧')}${button(1,'右侧')}</div></div>
    <div class="ezAB" role="group" aria-label="切换三维姿态">${button(0,'参考')}<label class="ezPick" title="更换参考动作"><span aria-hidden="true">⌄</span><select aria-label="更换参考动作"></select></label>${button(1,'当前')}</div>
    <div class="ezGaps" hidden></div>
    <div class="ezStatus" role="status"></div>
    <div class="ezSummary"><span></span><button class="ezMore"></button></div>
    <div class="ezTable" role="table" aria-label="肌群张力对照，单位牛顿">
     <div class="ezLine ezLabels" role="row">${['肌群','参考','当前','变化'].map(x=>'<span role="columnheader">'+x+'</span>').join('')}</div>
     <div class="ezRows" role="presentation"></div>
    </div>
    <p class="ezFine">${arm?'同一动作进度 · 左臂估算':'同一动作进度 · 单侧估算 · 躯干按双侧均分'}</p>
    ${observations[id]?`<details class="ezWatch"><summary>更多动作问题 · 视频观察清单</summary>
    <p>以下现象还没有独立的张力模拟，可对照训练视频观察。</p>
    ${observations[id].map(([title,body])=>'<h3>'+title+'</h3><p>'+body+'</p>').join('')}</details>`:''}
   </div>
 <dialog class="ezDialog"><h2>怎样看这次对比</h2>
 <p>选一个场景，模型会停在适合观察的时刻。用「参考」旁的下拉箭头选对照动作。点播放或拖动时间轴，再点「参考」和「当前」切换同一进度的姿态。拖动模型可以旋转。打开「参考线」可叠加同一进度的参考关节连线。</p>
 <p>默认按张力着色，颜色越红，估算张力越大。点图例切到差值，红色表示比同一时刻的参考高，蓝色表示更低。差值在 10 N 或较大值的 2% 以内时显示灰色，取两者中较大者。表格保留原始差值。没有单独估算的肌肉也显示灰色。默认列出所有主要肌群，点部位标题可展开该部位的其他肌群。点肌群名称可突出显示，再点「局部」可单独观察。</p>
 <p>使用统一参考体型和固定负荷，保留原时间轴的 61 个采样点，在杠片支撑变化时加密至 120 Hz。相邻时刻间按时间插值。点「力矩缺口」可定位到该段峰值，数值按单侧或单节段列出。Pro 中可查看原有姿态估算和动态分析，两种求解口径可能不同。</p>
 <p>开肘、夹肘和前倾描述可观察到的差别，实际关节角由握杠等约束决定。组合场景同时改变多个参数，想看单项影响可切换参考动作。</p>
 <p>场景是指定姿势的演示。站距和握距是技术选择，模型不能判断个人损伤风险或诊断肌肉薄弱。个体体型、动作速度和其他参数可在 Pro 中研究。</p>
 <button>知道了</button></dialog>`
 $('main').append(panel)
 const model=m.createModel(compileHuman({}))
 const {scene:view,layers}=stage
 const ghost=document.createElementNS('http://www.w3.org/2000/svg','svg')
 ghost.classList.add('ezGhost')
 ghost.setAttribute('aria-hidden','true')
 $('.stage').append(ghost)
 const legend=document.createElement('button')
 legend.className='ezLegend'
 $('.ezSummary').before(legend)
 const solve=(p,t)=>model.solve(p,t,{kg:loadKg(id),massKg:loadKg(id),motor:true,inverse:false,muscles:false,column:true})
 let baseline
 view.onProjection((_,project)=>{
  if(!active||!baseline)return
  const lines=arm?[['upper_arm_l','forearm_l','hand_l']]:bench?
    [['hand_l','forearm_l','upper_arm_l','upper_arm_r','forearm_r','hand_r']]:
    [['foot_l','shin_l','thigh_l','thigh_r','shin_r','foot_r'],['pelvis','spine_01','spine_02','spine_03','spine_04','spine_05','neck_01']]
  const pos=name=>project(new Vector3(...baseline.joints[name].world))
  ghost.innerHTML=lines.map(line=>{
   const pts=line.map(pos)
   return '<polyline points="'+pts.map(p=>p.x+','+p.y).join(' ')+'"/>'+pts.map(p=>'<circle cx="'+p.x+'" cy="'+p.y+'" r="3"/>').join('')
  }).join('')
 })
 const refPicker=$('.ezPick select')
 refPicker.add(new Option('默认 · '+reference[id],'base'))
 for(const [group,options] of categories){
  const g=document.createElement('optgroup')
  g.label=group
  for(const v of options)g.append(new Option(v.name,v.id))
  refPicker.append(g)
 }
 function setRef(v){
  refScene=v
  staticParams=parameters(m,v)
  for(const o of refPicker.options)o.disabled=o.value===scene.id
  refPicker.value=v.id
  $('.ezAB button').textContent='参考 · '+(v===all[0]?reference[id]:v.name)
 }
 refPicker.onchange=()=>{
  setRef(all.find(v=>v.id===refPicker.value)??all[0])
  comparison(false);table();draw();load()
 }
 const gaps=$('.ezGaps')
 function showGaps(){
  gaps.replaceChildren()
  for(const [label,row] of [['当前',data[scene.id]],['参考',data[refScene.id]]]){
   for(const e of gapEvents(row)){
    const link=document.createElement('button')
    link.textContent=label+' · '+e.at.toFixed(3)+' s · '+e.name+'力矩缺口 '+e.peak.toFixed(1)+' N·m ›'
    link.onclick=()=>{comparison(label==='参考');jump(e.at/row.seconds)}
    gaps.append(link)
   }
  }
  gaps.hidden=!gaps.childElementCount
 }
 const runner=trialRunner(signal)
 const status=$('.ezStatus')
 function highlight(index){
  selected=index
  layers.preview(data.base?.groups[index]?.[1]??[])
  stage.paint()
  for(const {i,r} of rows)r.querySelector('button').setAttribute('aria-pressed',i===selected)
 }
 function table(){
  showGaps()
  const groups=data.base?.groups??[],sections=muscleSections(m,groups)
  const host=$('.ezRows')
  host.replaceChildren()
  rows=[]
  let major=0
  const extra=sections.filter(g=>g.other.length)
  const open=extra.every(g=>expanded.has(g.id))
  $('.ezMore').hidden=!extra.length
  $('.ezMore').textContent=open?'收起辅助肌群':'全部展开'
  $('.ezMore').onclick=()=>{
   for(const g of extra)open?expanded.delete(g.id):expanded.add(g.id)
   table();draw()
  }
  for(const g of sections){
   major+=g.major.length
   const more=expanded.has(g.id)
   const list=more?[...g.major,...g.other]:g.major
   const block=document.createElement('div')
   block.setAttribute('role','rowgroup')
   block.setAttribute('aria-label',g.label)
   block.className='ezRegion'
   const head=document.createElement('div')
   head.setAttribute('role','row')
   const cell=document.createElement('div')
   cell.setAttribute('role','rowheader')
   cell.setAttribute('aria-colspan','4')
   const title=document.createElement(g.other.length?'button':'div')
   title.className='ezRegionTitle'
   title.innerHTML='<strong>'+g.label+'</strong><span>'+list.length+' / '+(g.major.length+g.other.length)+'</span>'
   if(g.other.length){
    title.setAttribute('aria-expanded',more)
    title.setAttribute('aria-label',(more?'收起':'展开')+g.label+'的其他 '+g.other.length+' 组肌肉')
    title.onclick=()=>{
     if(more)expanded.delete(g.id);else expanded.add(g.id)
     table();draw()
     document.getElementById(title.id)?.focus({preventScroll:true})
    }
    title.id='ez-region-'+g.id
   }
   cell.append(title);head.append(cell);block.append(head)
   for(const i of list){
    const r=document.createElement('div')
    r.className='ezLine ezValue'
    r.dataset.major=g.major.includes(i)
    r.setAttribute('role','row')
    r.innerHTML='<span role="cell"><button></button></span><span role="cell"></span><b role="cell"></b><strong role="cell"></strong>'
    const b=r.querySelector('button')
    b.textContent=groups[i][0]
    b.disabled=!groups[i][1]?.length
    b.setAttribute('aria-pressed',selected===i)
    b.onclick=()=>{highlight(selected===i?-1:i);draw()}
    block.append(r)
    rows.push({i,r})
   }
   host.append(block)
  }
  if(selected>=0&&!rows.some(r=>r.i===selected))highlight(-1)
  $('.ezSummary span').textContent=groups.length?'主要肌群 '+major+' 组 · 显示 '+rows.length+' / '+groups.length:''
 }
 function read(row,j,k){
  const lo=Math.floor(k),hi=Math.ceil(k)
  const x=row?.values[lo]?.[1+j],y=row?.values[hi]?.[1+j]
  return x==null||y==null?null:x+(y-x)*(k-lo)
 }
 function render(t){
  const d=data[scene.id],ref=data[refScene.id],groups=data.base?.groups??[]
  ghost.toggleAttribute('hidden',!guide||baseView)
  baseline=guide&&!baseView?solve(staticParams,t):null
  const frame=solve(baseView?staticParams:current,t)
  frame.preview=true
  frame.muscleView=layers.atlas?'atlas':'difference'
  legend.hidden=layers.atlas
  frame.tensionColorsBySide={l:{},r:{}}
  const now=indexAt(d,t),base=indexAt(ref,t)
  if(d&&ref){
   const contact=d.times&&t*d.seconds<=.2
   const deficit=[ref,d].map((x,i)=>Math.max(x.gaps?.[Math.floor(i?now:base)]??0,x.gaps?.[Math.ceil(i?now:base)]??0))
   const flags=[ref,d].flatMap((x,i)=>[x.values[Math.floor(i?now:base)]?.[0],x.values[Math.ceil(i?now:base)]?.[0]])
   status.textContent=flags.some(x=>x==null)?'这段动作缺少有效解':flags.includes(0)?
    deficit.some(Boolean)?(deficit.every(Boolean)?'两组':deficit[0]?'参考':'当前')+'动作在这一段有肌肉力矩缺口，张力仅供观察。':'部分约束未满足，仅供观察':contact?'离地前后对采样频率敏感，请结合力矩缺口看张力变化。':''
  }
  const values=[]
  for(const s of arm?[0]:[0,1]){
   const colors=frame.tensionColorsBySide[s?'r':'l']
   groups.forEach(([,meshes],i)=>{
    const j=i+s*groups.length,a=read(ref,j,base),b=read(d,j,now),diff=a==null||b==null?null:b-a
    if(s===side)values[i]=[a,b,diff]
    const tint=selected>=0&&selected!==i?0x666973:displayTint(a,b,{reference:baseView,absolute,arm})
    for(const mesh of meshes??[])colors[mesh]=tint
   })
  }
  for(const {i,r} of rows){
   const [a,b,delta]=values[i]
   const v=delta==null?null:(Math.round(b*10)-Math.round(a*10))/10
   r.children[1].textContent=fixed(a)
   r.children[2].textContent=fixed(b)
   r.children[3].textContent=v==null?'—':v===0?'持平':(v>0?'+':'−')+fixed(Math.abs(v))
   r.dataset.sign=v>0?'up':v<0?'down':''
  }
  stage.present(frame,baseView?staticParams:current)
 }
 function comparison(on){
  baseView=on
  press('.ezAB',on?0:1)
  legend.innerHTML=on||absolute?'张力 <i></i> 低至高 ⇄':'差值 <em></em> 高于参考 <em></em> 低于参考 ⇄'
  $('.ezLegend').setAttribute('aria-label',on?'参考动作张力':absolute?'张力着色，切换到差值':'差值着色，切换到张力')
  $('.ezLegend').disabled=on
  $('.ezGuide').disabled=on
  $('.ezLegend').classList.toggle('ref',on||absolute)
 }
 async function load(){
  pending?.abort()
  const own=pending=new AbortController()
  const candidate=scene
  try{
   if(!data.base&&globalThis.motionLabEasy?.[id]){
    try{
     const r=await fetch(globalThis.motionLabEasy[id],{signal:own.signal})
     if(!r.ok)throw Error()
     const x=await r.json()
     if(own.signal.aborted)return
     if(all.every(c=>x[c.id]?.values?.length>=samples))data=x
    }catch{if(own.signal.aborted)return}
   }
   for(const s of [all[0],refScene,candidate])if(!data[s.id]){
    const trial=trialFor(m,s,s.id==='pro'?current:undefined)
    const frames=await runner.collect(m,trial,own.signal,n=>{status.textContent='计算张力 '+n+' / '+trial.frames.length},{level:4,joint:true})
    if(!frames||own.signal.aborted)return
    data[s.id]=compress(frames)
    if(s.id==='base')table()
   }
   if(own.signal.aborted||!active)return
   const {pro,...fixed}=data
   cache.set(id,fixed)
   table();draw()
  }catch(e){
   if(!own.signal.aborted){status.textContent='未取得张力数据，请重新选择场景';console.error(e)}
  }
 }
 function choose(s,initial=false){
  scene=s
  setRef(s===refScene?all[0]:refScene)
  current=s.pose??parameters(m,s)
  $('.ezNote').textContent=s.note
  $('.ezAB button:last-child').textContent='当前 · '+s.name
  press('.ezChoices',s.id);press('.ezTabs',category)
  comparison(false)
  status.textContent=data[s.id]?'':'正在载入张力对照…'
  table()
  highlight(-1)
  if(!initial){
   chosen=true
   jump(firstTime(m,s))
  }
  load()
 }
 function options(){
  $('.ezChoices').innerHTML=categories[category][1].map(s=>button(s.id,s.name+icon('check',15))).join('')
 }
 function on(cls,fn){$(cls).onclick=e=>{const b=e.target.closest('button');if(b)fn(b.dataset.value)}}
 on('.ezTabs',v=>{if(category!==+v){category=+v;options();choose(categories[category][1][0])}})
 on('.ezChoices',v=>choose(all.find(s=>s.id===v)))
 on('.ezAB',v=>{comparison(v==='0');draw()})
 on('.ezSide',v=>{side=+v;press('.ezSide',side);table();draw()})
 $('.ezGuide').onclick=()=>{guide=!guide;$('.ezGuide').setAttribute('aria-pressed',guide);draw()}
 $('.ezLegend').onclick=()=>{absolute=!absolute;comparison(false);draw()}
 $('.ezHelp').onclick=()=>{pause();$('.ezDialog').showModal()}
 $('.ezDialog button').onclick=()=>$('.ezDialog').close()
 $('.ezReset').onclick=()=>jump(firstTime(m,scene))
 signal.addEventListener('abort',()=>{
  states.set(id,{scene:scene.id,pose:scene.pose,t:progress(),side,chosen,absolute,ref:refScene.id,expanded:[...expanded]})
  pending?.abort()
  model.local?.dispose()
 },{once:true})
 return {
  enter({preset,carry,pose}){
   if(carry)chosen=true
   active=true
   const match=all.find(s=>'easy-'+s.id===preset)
   if(match&&!chosen)scene=match
   // A Pro draft can be previewed without replacing or publishing a preset.
   // Only the pose crosses over. The comparison keeps its standard load.
   if(!pose&&memo.scene==='pro')pose=memo.pose
   if(pose&&!match){
    const key=JSON.stringify(pose)
    const fixed=all.slice(1).find(s=>JSON.stringify(parameters(m,s))===key)
    if(key!==proKey)delete data.pro
    proKey=key
    chosen=false
    scene=fixed??{id:'pro',name:'Pro 姿态',pose:structuredClone(pose),at:progress(),
      note:'沿用 Pro 姿态，以 Easy 的参考体型和固定负重对比。'}
   }
   category=Math.max(0,categories.findIndex(([,list])=>list.some(s=>s.id===scene.id)))
   options();press('.ezSide',side);choose(scene,true)
   return {time:memo.t??firstTime(m,scene)}
  },
  leave(){
   active=false
   pending?.abort()
   baseline=null
   ghost.setAttribute('hidden','')
   layers.preview(null)
   stage.paint()
   if(!chosen)return
   chosen=false
   return {parameters:structuredClone(current),id:scene.id}
  },
  toggleReference(){comparison(!baseView);draw()},
  render
 }
}
