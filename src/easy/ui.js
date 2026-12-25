import {observations} from './observations.js'
import {Vector3} from 'three'
import {surfaceLayer} from '../render/surface.js'
import {standardView,zoomStep} from '../render/view.js'
import {displayTint} from './colors.js'
import {compileHuman} from '../simulation/contract.js'
import {trialRunner} from '../presentation/trial-runner.js'
import {phaseIndex} from '../core/motion.js'
import {paths} from '../presentation/navigation.js'
import {library,reference,loadKg,parameters,cases} from './scenarios.js'
import {samples,compress,trialFor,needsPace,pairFor,elapsed,phaseAt} from './data.js'

const icons={
 play:'M8 4v16l13-8Z',pause:'M7 5v14M17 5v14',check:'M4 12l5 5L20 6',
 fit:'M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5',
 plus:'M5 12h14M12 5v14',minus:'M5 12h14',
 reset:'M3 10a9 9 0 1 1 1 7M3 4v6h6',
 info:'M12 21a9 9 0 1 0 0-18 9 9 0 1 0 0 18M12 11v5m0-9v.5',
 tune:'M3 7h5m4 0h9M3 17h9m4 0h5M8 5v4h4V5zM12 15v4h4v-4z',
 change:'M3 18h18M5 14V9m7 5V4m7 10v-3',
 cube:'M12 2l9 5v10l-9 5-9-5V7L12 2ZM3 7l9 5 9-5m-9 5v10',
 group:'M4 4h6v6H4zm10 0h6v6h-6zM4 14h6v6H4zm10 0h6v6h-6z'
}
const icon=(key,size=18)=>'<svg aria-hidden="true" width="'+size+'" height="'+size+'" viewBox="0 0 '+(paths[key]?'27 27':'24 24')+'" fill="'+(key==='play'?'currentColor':'none')+'" stroke="currentColor" stroke-width="'+(key==='pause'?4:1.8)+'" stroke-linecap="round" stroke-linejoin="round"><path d="'+(paths[key]??icons[key])+'"/></svg>'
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
  b.onclick=()=>{if(k!==mode)change(k)}
  div.append(b)
 }
 return div
}

const stages={bench:'卧推',squat:'深蹲',deadlift:'传统硬拉','sumo-deadlift':'相扑硬拉','elbow-demo':'屈肘'}
const btn=(key,label)=>'<button data-tool="'+key+'" title="'+label+'" aria-label="'+label+'">'+icon(key,20)+'</button>'
const button=(value,label)=>'<button data-value="'+value+'">'+label+'</button>'
const cache=new Map()
const major=(id,s)=>{
 if(id==='elbow-demo')return []
 if(id==='bench')return ['胸大肌胸肋部','胸大肌锁骨部','三角肌前束','肱三头肌内外侧','肱三头肌长头',(s.startsWith('wrist')||s==='oneWrist')?'腕屈肌':'前锯肌']
 if(['gripIn','gripOut','gripWide','closeWide'].includes(s))return ['腕伸肌','腕屈肌','背阔肌','斜方肌','竖脊肌','臀大肌']
 return ['股四头肌','臀大肌','腘绳肌群','竖脊肌','臀中肌','大收肌']
}
const firstTime=(m,s)=>s.at??(m.id.includes('deadlift')?.1:.5)
const numbers=new Intl.NumberFormat('en-US',{maximumFractionDigits:1})
const fixed=x=>x==null?'—':numbers.format(x)
export function mountEasy(pkg,packages,signal,states,openPro){
 const {motion:m,equipment}=pkg,id=m.id,arm=id==='elbow-demo',bench=id==='bench'
 const categories=library[id],all=cases(id)
 const memo=states.get(id)??{}
 let chosen=memo.chosen??false
 let scene=all.find(s=>s.id===memo.scene)??all[1],t=memo.t??firstTime(m,scene),cam=memo.cam??'iso'
 let side=memo.side??0,playing=false,raf,last,baseView=false,guide=false,absolute=memo.absolute??true,original=false,more=false,selected=-1
 let category=categories.findIndex(([,list])=>list.some(s=>s.id===scene.id))
 const $=s=>document.querySelector(s)
 const press=(selector,value)=>document.querySelectorAll(selector+' button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.value===String(value)))
 let refScene=all.find(v=>v.id===memo.ref&&v!==scene)??all[0]
 let staticParams=parameters(m,refScene)
 let current=parameters(m,scene),data=cache.get(id)??{},pending,rows=[]
 const menu=packages.filter(p=>library[p.motion.id]).sort((a,b)=>Object.keys(stages).indexOf(a.motion.id)-Object.keys(stages).indexOf(b.motion.id))
 document.body.innerHTML=`
 <div class="ezTop">
   <div class="ezBrand"><svg viewBox="0 0 45 28" width="37" fill="currentColor"><path d="M0 26 13 2h7l2 13L31 2h8l5 24h-8L33 12 23 26h-6l-2-13-7 13Z"/></svg>MotionLab</div>
   <div class="ezLifts" role="navigation" aria-label="动作">${menu.map(({motion:x})=>`<a href="#motion=${x.id}" ${id===x.id?'aria-current="page"':''}>${icon(x.navigation?.icon??'arm',23)}${stages[x.id]}</a>`).join('')}</div>
 </div>
 <div class="ezBody">
  <div class="ezViewer">
   <div class="ezStage">
    <canvas aria-label="${m.name}三维模型，拖动旋转，双指缩放"></canvas>
    <svg class="ezGhost" aria-hidden="true" hidden></svg>
    <div class="ezCaption"><div>${m.name} <span>·</span> ${loadKg(id)} kg</div><h1></h1><button class="ezGuide" aria-pressed="false">${icon('cube',15)}参考线</button></div>
    <div class="ezTools">${btn('plus','放大')}${btn('minus','缩小')}${btn('fit','恢复视角')}</div>
    <div class="ezCams ezSegment" role="group" aria-label="观察角度">${m.display.cameras.filter(c=>c.id!=='girdle').map(c=>button(c.id,(c.id==='iso'?icon('cube',16):'')+c.label)).join('')}</div>
    <button class="ezLegend" title="切换张力与差值着色"></button>
   </div>
   <div class="ezPlayer">
    <button class="ezPlay" aria-label="播放">${icon('play',20)}</button>
    <div class="ezPosition"><b></b><span></span></div>
    <input aria-label="动作进度" type="range" min="0" max="1000" step="1">
    <button class="ezSpeed" title="播放速度">1×</button>
    ${btn('reset','回到观察帧')}
   </div>
  </div>
  <div class="ezPanel">
   <div class="ezPeek" aria-label="主要肌肉张力变化"></div>
   <div class="ezBlock">
    <div class="ezHeading"><h2>动作选择</h2><button class="ezHelp" aria-label="查看模拟说明">${icon('info',20)}</button></div>
    <div class="ezTabs ezSegment" role="group" aria-label="场景分类" ${categories.length===1?'hidden':''}>${categories.map(([label],i)=>button(i,label)).join('')}</div>
    <div class="ezChoices" role="group" aria-label="动作场景"></div>
    <p class="ezNote"></p>
   </div>
   <div class="ezBlock ezReport">
    <div class="ezHeading"><h2>肌肉张力 <small>N</small></h2><div class="ezSide ezSegment" role="group" aria-label="身体侧别" ${arm?'hidden':''}>${button(0,'左侧')}${button(1,'右侧')}</div></div>
    <div class="ezAB" role="group" aria-label="切换三维姿态">${button(0,'参考')}<label class="ezPick" title="更换参考动作"><span aria-hidden="true">⌄</span><select aria-label="更换参考动作"></select></label>${button(1,'当前')}</div>
    <div class="ezPace" hidden>
     <div class="ezClocks ezSegment" role="group" aria-label="动作节奏">${button(0,'渐进节奏')}${button(1,'原节奏')}</div>
     <p></p>
    </div>
    <div class="ezStatus" role="status"></div>
    <div class="ezTable" role="table" aria-label="肌群张力对照，单位牛顿">
     <div class="ezLine ezLabels" role="row">${['肌群','参考','当前','变化'].map(x=>'<span role="columnheader">'+x+'</span>').join('')}</div>
     <div class="ezRows" role="rowgroup"></div>
    </div>
    <button class="ezMore"></button>
    <p class="ezFine">${arm?'同一动作进度 · 左臂估算':'同一动作进度 · 单侧估算 · 躯干按双侧均分'}</p>
    ${observations[id]?`<details class="ezWatch"><summary>更多动作问题 · 视频观察清单</summary>
    <p>以下现象还没有独立的张力模拟，可对照训练视频观察。</p>
    ${observations[id].map(([title,body])=>'<h3>'+title+'</h3><p>'+body+'</p>').join('')}</details>`:''}
   </div>
  </div>
 </div>
 <dialog class="ezDialog"><h2>怎样看这次对比</h2>
 <p>选一个场景，模型会停在适合观察的时刻。用「参考」旁的下拉箭头选对照动作。点播放或拖动时间轴，再点「参考」和「当前」切换同一进度的姿态。拖动模型可以旋转。打开「参考线」可叠加同一进度的参考关节连线。</p>
 <p>默认按张力着色，颜色越红，估算张力越大。点图例切到差值，红色表示比同一时刻的参考高，蓝色表示更低。差值在 10 N 或较大值的 2% 以内时显示灰色，取两者中较大者。表格保留原始差值。没有单独估算的肌肉也显示灰色。点肌群名称可突出显示该肌群。</p>
 <p>使用统一参考体型和固定负荷，基于 V92 全身动态求解的 61 个时刻，在相邻时刻间插值。Pro 中可查看原有姿态估算和动态分析，两种求解口径可能不同。</p>
 <p>开肘、夹肘和前倾描述可观察到的差别，实际关节角由握杠等约束决定。组合场景同时改变多个参数，想看单项影响可切换参考动作。</p>
 <p>场景是指定姿势的演示。站距和握距是技术选择，模型不能判断个人损伤风险或诊断肌肉薄弱。个体体型、动作速度和其他参数可在 Pro 中研究。</p>
 <button>知道了</button></dialog>`
 const mode=modeControl('easy',()=>{
  const edited=chosen
  chosen=false
  openPro({p:structuredClone(current),t,side:'both',preset:'easy-'+scene.id},edited)
 })
 $('.ezTop').append(mode)
 const model=m.createModel(compileHuman({})),display={...m.display,minWidth:bench?undefined:1.45}
 if(bench)display.cameras=m.display.cameras.map(c=>c.id==='iso'?{...c,pose:[-142,30,2.15,.21,.21]}:c)
 const view=standardView($('canvas'),()=>press('.ezCams',''),undefined,{display,equipment})
 view.layers('tension',[],null,surfaceLayer([],1))
 view.resize()
 const solve=p=>model.solve(p,t,{kg:loadKg(id),massKg:loadKg(id),motor:true,inverse:false,muscles:false,column:true})
 const ghost=$('.ezGhost')
 let baseline
 view.onProjection((_,project)=>{
  if(!baseline)return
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
  original=false
  setRef(all.find(v=>v.id===refPicker.value)??all[0])
  comparison(false);table();draw();load()
 }
 const pace=$('.ezPace')
 let activePair
 function updatePace(){
  activePair=pairFor(data[scene.id],data[refScene.id],original)
  const {available,paced}=activePair
  pace.hidden=!available
  if(!available)return
  press('.ezClocks',+original)
  const source=needsPace(data[scene.id])?'当前':'参考'
  pace.querySelector('p').textContent=source+'动作在原节奏下有力矩缺口。'+(paced?'两组同步放慢起步和收尾，中段加快，总时长与负重不变。':'可切换到渐进节奏对比。')
 }
 const runner=trialRunner(signal)
 const status=$('.ezStatus'),seek=$('.ezPlayer input'),play=$('.ezPlay')
 const tool=k=>$('[data-tool="'+k+'"]')
 const setCam=k=>{cam=k;press('.ezCams',k);view.setView(k)}
 function table(){
  updatePace()
  const groups=data.base?.groups??[],top=major(id,scene.id)
  const indices=groups.map((_,i)=>i).sort((a,b)=>(top.indexOf(groups[a][0])+1||100)-(top.indexOf(groups[b][0])+1||100))
  const list=more?indices:indices.slice(0,6)
  $('.ezMore').hidden=groups.length<=6
  $('.ezMore').textContent=more?'收起肌群':'查看全部 '+groups.length+' 组肌肉'
  $('.ezRows').replaceChildren()
  $('.ezPeek').innerHTML=list.slice(0,2).map(i=>'<div>'+groups[i][0]+' <b></b></div>').join('')
  rows=list.map(i=>{
   const r=document.createElement('div')
   r.className='ezLine ezValue'
   r.setAttribute('role','row')
   r.innerHTML='<span role="cell"><button>'+groups[i][0]+'</button></span><span role="cell"></span><b role="cell"></b><strong role="cell"></strong>'
   const b=r.querySelector('button')
   b.disabled=!groups[i][1]?.length
   b.setAttribute('aria-pressed',selected===i)
   b.onclick=()=>{
    selected=selected===i?-1:i
    view.layers('tension',[],null,selected<0?surfaceLayer([],1):surfaceLayer(groups[i][1]))
    table();draw()
   }
   $('.ezRows').append(r)
   return {i,r}
  })
 }
 function read(row,j){
  const k=t*(samples-1),lo=Math.floor(k),hi=Math.ceil(k)
  const x=row?.values[lo]?.[1+j],y=row?.values[hi]?.[1+j]
  return x==null||y==null?null:x+(y-x)*(k-lo)
 }
 function draw(){
  const {current:d,reference:ref,paced}=activePair,groups=data.base?.groups??[]
  ghost.toggleAttribute('hidden',!guide||baseView)
  baseline=guide&&!baseView?solve(staticParams):null
  const frame=solve(baseView?staticParams:current)
  frame.muscleView='difference'
  frame.tensionColorsBySide={l:{},r:{}}
  const at=t*(samples-1)
  if(d&&ref){
   const deficit=[ref,d].map(x=>Math.max(x.gaps?.[Math.floor(at)]??0,x.gaps?.[Math.ceil(at)]??0))
   const flags=[ref,d].flatMap(x=>[x.values[Math.floor(at)]?.[0],x.values[Math.ceil(at)]?.[0]])
   status.textContent=flags.some(x=>x==null)?'这段动作缺少有效解':flags.includes(0)?
    deficit.some(Boolean)?(deficit[0]?'参考':'当前')+'动作在这一段有肌肉力矩缺口，张力仅供观察。':'部分约束未满足，仅供观察':''
  }
  const values=[]
  for(const s of arm?[0]:[0,1]){
   const colors=frame.tensionColorsBySide[s?'r':'l']
   groups.forEach(([,meshes],i)=>{
    const j=i+s*groups.length,a=read(ref,j),b=read(d,j),diff=a==null||b==null?null:b-a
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
  $('.ezPeek').querySelectorAll('div').forEach((el,i)=>{
   const r=rows[i].r
   el.dataset.sign=r.dataset.sign
   el.lastChild.textContent=r.lastChild.textContent+(['持平','—'].includes(r.lastChild.textContent)?'':' N')
  })
  view.update(frame,{bar:cam!=='back'||!bench,bench:cam!=='back',line:false})
  const time=paced?elapsed(t):t
  seek.value=Math.round(time*1000);seek.style.setProperty('--v',time*100+'%')
  const duration=d?.seconds??m.duration
  $('.ezPosition b').textContent=m.phases[phaseIndex(m,t)].name
  $('.ezPosition span').textContent=(duration*time).toFixed(2)+' s'
 }
 function comparison(on){
  baseView=on
  press('.ezAB',on?0:1)
  $('.ezCaption h1').textContent=on?(refScene===all[0]?reference[id]:refScene.name):scene.name
  $('.ezLegend').innerHTML=on||absolute?'张力 <i></i> 低至高 ⇄':'差值 <em></em> 高于参考 <em></em> 低于参考 ⇄'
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
     if(all.every(c=>x[c.id]?.values?.length===samples))data=x
    }catch{if(own.signal.aborted)return}
   }
   for(const s of [all[0],refScene,candidate])if(!data[s.id]){
    const frames=await runner.collect(m,trialFor(m,s),own.signal,n=>{status.textContent='计算张力 '+n+' / '+samples},{level:4,joint:true})
    if(!frames||own.signal.aborted)return
    data[s.id]=compress(frames)
    if(s.id==='base')table()
   }
   if([candidate,refScene].some(s=>needsPace(data[s.id]))){
    for(const s of [candidate,refScene])if(!data[s.id].paced){
     const frames=await runner.collect(m,trialFor(m,s,true),own.signal,n=>{status.textContent='核对动作节奏 '+n+' / '+samples},{level:4,joint:true})
     if(!frames||own.signal.aborted)return
     data[s.id].paced=compress(frames)
    }
   }
   cache.set(id,data)
   table();draw()
  }catch(e){
   if(!own.signal.aborted){status.textContent='未取得张力数据，请重新选择场景';console.error(e)}
  }
 }
 function stop(){
  playing=false;cancelAnimationFrame(raf)
  play.innerHTML=icon('play',20);play.setAttribute('aria-label','播放')
 }
 function choose(s,initial=false){
  if(selected>=0)view.layers('tension',[],null,surfaceLayer([],1))
  stop();scene=s;selected=-1;more=false;original=false
  setRef(s===refScene?all[0]:refScene)
  current=parameters(m,s)
  $('.ezNote').textContent=s.note
  $('.ezAB button:last-child').textContent='当前 · '+s.name
  press('.ezChoices',s.id);press('.ezTabs',category)
  if(!initial){chosen=true;t=firstTime(m,s)}
  comparison(false)
  setCam(initial?(memo.cam??s.cam??'iso'):s.cam??'iso')
  status.textContent=data[s.id]?'':'正在载入张力对照…'
  table();draw();load()
 }
 function options(){
  $('.ezChoices').innerHTML=categories[category][1].map(s=>button(s.id,s.name+icon('check',15))).join('')
 }
 function on(cls,fn){$(cls).onclick=e=>{const b=e.target.closest('button');if(b)fn(b.dataset.value)}}
 on('.ezTabs',v=>{if(category!==+v){category=+v;options();choose(categories[category][1][0])}})
 on('.ezChoices',v=>choose(all.find(s=>s.id===v)))
 on('.ezClocks',v=>{stop();original=v==='1';updatePace();draw()})
 on('.ezAB',v=>{comparison(v==='0');draw()})
 on('.ezCams',v=>{setCam(v);draw()})
 on('.ezSide',v=>{side=+v;press('.ezSide',side);table();draw()})
 $('.ezGuide').onclick=()=>{guide=!guide;$('.ezGuide').setAttribute('aria-pressed',guide);draw()}
 $('.ezLegend').onclick=()=>{absolute=!absolute;comparison(false);draw()}
 $('.ezMore').onclick=()=>{more=!more;selected=-1;view.layers('tension',[],null,surfaceLayer([],1));table();draw()}
 $('.ezHelp').onclick=()=>{stop();$('.ezDialog').showModal()}
 $('.ezDialog button').onclick=()=>$('.ezDialog').close()
 tool('plus').onclick=()=>view.zoom(zoomStep)
 tool('minus').onclick=()=>view.zoom(1/zoomStep)
 tool('fit').onclick=()=>setCam(scene.cam??'iso')
 tool('reset').onclick=()=>choose(scene)
 seek.oninput=()=>{stop();const time=+seek.value/1000;t=activePair.paced?phaseAt(time):time;draw()}
 const speed=$('.ezSpeed')
 let rate=1
 speed.onclick=()=>{rate=rate===1?.5:rate===.5?.25:1;speed.textContent=rate+'×'}
 function tick(now){
  const {current,paced}=activePair
  const time=((paced?elapsed(t):t)+Math.min(200,now-last)*rate/(1000*(current?.seconds??m.duration)))%1
  t=paced?phaseAt(time):time
  last=now;draw();raf=requestAnimationFrame(tick)
 }
 play.onclick=()=>{
  if(playing)return stop()
  playing=true;last=performance.now();raf=requestAnimationFrame(tick)
  play.innerHTML=icon('pause',18);play.setAttribute('aria-label','暂停')
 }
 document.addEventListener('keydown',e=>{
  if($('dialog[open]')||e.metaKey||e.ctrlKey||e.altKey)return
  if(e.code==='Space'&&!e.target.closest('button,a,input')){e.preventDefault();if(!e.repeat)play.click()}
  if(e.code==='KeyB'&&!e.repeat){comparison(!baseView);draw()}
 },{signal})
 signal.addEventListener('abort',()=>{
  states.set(id,{scene:scene.id,t,side,cam,chosen,absolute,ref:refScene.id})
  cancelAnimationFrame(raf);pending?.abort();view.dispose();model.local?.dispose()
 },{once:true})
 options();press('.ezSide',side);choose(scene,true)
}
