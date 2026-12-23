import {Color} from 'three'
import {heatTint} from '../../render/palette.js'
import {mountSurface} from '../../presentation/surface.js'
import {groups,bundles,readExtra,matchStrength} from './recruit.js'

const fmt=v=>Number.isFinite(v)?v.toFixed(1):'—'
const allMuscles=new Set(groups.flatMap(g=>g.meshes))
const axes={hip_flexion:'屈髋',hip_adduction:'髋内收外展',knee_angle:'屈膝',ankle_angle:'踝角'}
export function musclePanel(ctx,model,select,getSide,setSide,getMode,setMode,paint){
 const {$,all,draw,active,base,signal}=ctx
 let settings=readExtra({}),chosen=0,expanded=false,solo=false,diff=false,frozen,current
 const surface=mountSurface($('[data-surface]'),()=>{paint();draw()})
 const strength=$('#legStrength'),region=$('#legLimitRegion'),limb=$('#legLimitSide'),limit=$('#legLimit')
 const ref=$('#legRef'),details=$('#legBundles')
 for(let n=8;n<=20;n++)strength.add(new Option(n/10+'× · 参考 '+n*10+' kg',String(n/10)))
 for(const g of groups)region.add(new Option(g.label,g.id))
 function restore(extra){
  settings=readExtra({recruitment:extra})
  strength.value=settings.power;region.value=settings.region;limb.value=settings.limb;limit.value=settings.limit
  $('#ability').textContent=settings.limit+'%'
  limit.style.setProperty('--v',(settings.limit-40)/.6+'%')
 }
 restore(settings)
 strength.onchange=region.onchange=limb.onchange=limit.oninput=()=>{
  restore({power:+strength.value,region:region.value,limb:limb.value,limit:+limit.value})
  draw()
 }
 const metrics=groups.map((g,index)=>({id:'force-'+g.id,label:g.label,unit:' N',index}))
 function choose(index){
  chosen=index
  if(getMode()==='bones')setMode('muscles')
  paint()
 }
 const cells=groups.map((g,i)=>{
  const btn=document.createElement('button')
  btn.className='legRow'
  btn.innerHTML='<span>'+g.label+'</span><span></span><span></span><span></span>'
  btn.onclick=()=>select(metrics[i])
  $('#legRows').append(btn)
  return btn
 })
 for(const b of all('[data-limb]'))b.onclick=()=>{setSide(b.dataset.limb);draw()}
 $('#legLayers').onclick=()=>{
  const box=$('#legLayerBox')
  box.hidden=!box.hidden
  $('#legLayers').setAttribute('aria-expanded',String(!box.hidden))
 }
 document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&!$('#legLayerBox').hidden)$('#legLayers').click()
 },{signal})
 for(const k of ['Tendons','Connective','Head'])$('#leg'+k).onchange=()=>{paint();draw()}
 $('#showAll').onclick=()=>{expanded=!expanded;draw()}
 $('#legDetails').onclick=()=>{details.hidden=!details.hidden;draw()}
 $('#isolate').onclick=()=>{
  solo=!solo
  if(getMode()==='bones')setMode('muscles')
  paint();draw()
 }
 $('#differences').onclick=()=>{diff=!diff;draw()}
 $('#freeze').onclick=()=>{
  frozen={p:structuredClone(current),options:{...settings}}
  if(ref.options.length<3)ref.add(new Option('已存基准','snapshot'))
  ref.value='snapshot';draw()
 }
 ref.onchange=()=>draw()
 function baseline(p){
  if(ref.value==='snapshot')return {p:frozen.p,options:{...frozen.options,power:settings.power}}
  return {p:ref.value==='free'?p:base,options:{...settings,limit:100}}
 }
 function layers(view,mode){
  const show=mode!=='bones',target=groups[chosen].meshes
  view.layers(show?'tension':'bones',[],null,surface(target,show&&!solo),
   solo?new Set(target):mode==='focus'?allMuscles:null,
   {head:$('#legHead').checked,tendons:$('#legTendons').checked,connective:$('#legConnective').checked})
  $('#sqLegend').hidden=!show
 }
 function update(frame,p,t){
  current=p
  const side=getSide(),baselineData=baseline(p)
  const now=frame.simulation.recruitment
  const refs={}
  frame.muscleView=diff?'difference':'heat'
  frame.tensionColorsBySide={}
  for(const s of ['l','r']){
   const a=now[s],b=refs[s]=model.muscleAt(baselineData.p,t,s,baselineData.options)
   const colors=frame.tensionColorsBySide[s]={}
   for(const g of groups){
    g.meshes.forEach((mesh,j)=>{
     if(!a.y||diff&&!b.y){colors[mesh]=0x9e9fa8;return}
     const indices=g.meshes.length===1?g.indices:[g.indices[j]]
     const sum=r=>indices.reduce((v,i)=>v+r.y[i],0)
     const force=sum(a)
     if(!diff){
      // A fixed force scale per mesh. Never normalize by the current frame.
      colors[mesh]=heatTint(Math.sqrt(Math.min(1,force/(1100*indices.length))))
     }else{
      const change=force-sum(b)
      colors[mesh]=new Color(0xbab5b4).lerp(new Color(change>0?0xf43435:0x19bbb2),Math.min(1,Math.abs(change)/Math.max(80,sum(b)*.5))).getHex()
     }
    })
   }
  }
  const gain=matchStrength(now.l,now.r,refs.l,refs.r)
  const a=now[side],b=refs[side]
  const affected=[...new Set([...a.limited,...b.limited])].map(k=>axes[k])
  const state=$('#legState')
  state.classList.toggle('warn',!!(affected.length||a.error||b.error))
  const reason=r=>r.error==='capacity'?'手动降力后无可行解':'求解未收敛'
  state.textContent=(a.error?'当前 · '+reason(a):b.error?'基准 · '+reason(b):'主动张力估算 · '+settings.power+'×'+(gain>1?' · 已适配负重':''))+
    (affected.length?' · '+affected.join('、')+'边界近似':'')
  active('[data-limb]',button=>button.dataset.limb===side)
  $('#differences').setAttribute('aria-pressed',String(diff))
  $('#isolate').setAttribute('aria-pressed',String(solo))
  $('#isolate').textContent=solo?'返回':'单看'
  $('#showAll').textContent=expanded?'收起肌群':'全部肌群'
  const legend=$('#sqLegend')
  legend.classList.toggle('delta',diff)
  legend.firstElementChild.textContent=diff?'对比基准':'主动张力'
  legend.lastElementChild.textContent=diff?'下降 → 上升':'低 → 高'
  cells.forEach((btn,i)=>{
   btn.hidden=i>=5&&!expanded&&chosen!==i
   btn.classList.toggle('active',chosen===i)
   const x=a.sums?.[i],y=b.sums?.[i],delta=x-y
   const [,before,after,change]=btn.children
   before.textContent=fmt(y);after.textContent=fmt(x)
   const flat=Math.abs(delta)<.05
   change.textContent=!Number.isFinite(delta)?'—':flat?'持平':(delta>0?'+':'')+(y<1?fmt(delta)+' N':fmt(100*delta/y)+'%')
   change.title=Number.isFinite(delta)?fmt(delta)+' N':'无可比结果'
   change.className=flat?'':delta>0?'pos':delta<0?'neg':''
  })
  if(!details.hidden){
   const g=groups[chosen]
   details.innerHTML='<strong>'+g.label+' · 各束主动张力</strong>'+g.indices.map(i=>
    '<div>'+bundles[i]+'<span>'+fmt(a.y?.[i])+' N</span></div>').join('')+
    (a.x?'<div>单侧最高激活<span>'+fmt(100*Math.max(...a.x))+'%</span></div>':'')+
    '<small>颜色按每束 1100 N 的固定标尺显示，白色肌腱不参与着色。仅估算杠铃静载，忽略体重与惯性。</small>'
  }
  return {a,b,baselineData}
 }
 // Compute only half the cycle for these reversible motions. Cache by input,
 // never by progress; chart scrubbing always uses a fresh equilibrium.
 const cache=new Map()
 function trajectory(p,side,options,index){
  const key=JSON.stringify([p,side,options])
  if(!cache.has(key)){
   const samples=Array.from({length:51},(_,i)=>model.muscleAt(p,i/100,side,options).sums)
   if(cache.size>=6)cache.delete(cache.keys().next().value)
   cache.set(key,samples.concat(samples.slice(0,-1).reverse()))
  }
  return cache.get(key).map(s=>s?.[index]??null)
 }
 function projectLabel(view,frame,project,w,h,hidden){
  const pin=$('#legPin'),s=getSide(),g=groups[chosen]
  pin.hidden=true
  if(hidden||getMode()==='bones'||!view.layers.anchor)return
  const result=frame.simulation.recruitment[s]
  const target=g.meshes.map(m=>view.layers.anchor(m,s)).find(Boolean)
  if(!target)return
  const {x,y}=project(target)
  if(x<0||x>w||y<0||y>h)return
  const tag=pin.querySelector('span')
  tag.textContent=(s==='l'?'左':'右')+' · '+g.label+'   '+fmt(result.sums?.[chosen])+' N'
  pin.hidden=false
  const width=tag.offsetWidth
  const right=x+width+64<w
  const tx=Math.max(5,Math.min(w-width-5,right?x+60:x-60-width))
  const ty=Math.max(62,Math.min(h-92,y-75))
  tag.style.transform='translate('+tx+'px,'+ty+'px)'
  const dot=pin.querySelector('circle')
  dot.setAttribute('cx',x);dot.setAttribute('cy',y)
  pin.querySelector('path').setAttribute('d','M'+x+' '+y+' L'+(right?tx:tx+width)+' '+(ty+tag.offsetHeight/2))
 }
 return {metrics,update,choose,layers,restore,trajectory,projectLabel,
  options:()=>settings,extras:()=>({recruitment:{...settings}}),
  unSolo(){solo=false},
  reset(){
   restore(readExtra({}));ref.value='default';chosen=0;expanded=solo=diff=false
   details.hidden=true;$('#legExperiments').open=false
  }}
}
