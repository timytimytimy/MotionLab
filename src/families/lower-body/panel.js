import {mountAnnotations} from '../../presentation/annotations.js'
import {neutral,forceTint,deltaTint} from '../../render/palette.js'
import {mountLayers} from '../../presentation/layers.js'
import {compareValues} from '../../presentation/difference.js'
import {groups,bundles,readExtra,matchStrength} from './recruit.js'

const fmt=v=>Number.isFinite(v)?v.toFixed(1):'—'
const allMuscles=new Set(groups.flatMap(g=>g.meshes))
const axes={hip_flexion:'屈髋',hip_adduction:'髋内收外展',knee_angle:'屈膝',ankle_angle:'踝角'}
export function musclePanel(ctx,model,select,getSide,setSide,getMode,setMode,paint){
 const {$,all,draw,active,base}=ctx
 let settings=readExtra({}),chosen=0,expanded=false,solo=false,diff=false,frozen,current
 const anatomy=mountLayers(ctx,$('#legLayers'),$('#legLayerBox'),()=>{paint();draw()})
 anatomy.onAtlasChange(()=>{diff=false})
 const scale=ctx.motion.display.forcePerBundle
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
 $('#showAll').onclick=()=>{expanded=!expanded;draw()}
 $('#legDetails').onclick=()=>{details.hidden=!details.hidden;draw()}
 $('#isolate').onclick=()=>{
  solo=!solo
  if(getMode()==='bones')setMode('muscles')
  paint();draw()
 }
 $('#differences').onclick=()=>{diff=!diff;if(diff)anatomy.clearAtlas();draw()}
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
 let showLegend=false
 function layers(view,mode){
  const target=groups[chosen].meshes
  const {only}=anatomy.apply(view,{mode,targets:target,solo,visible:solo?new Set(target):mode==='focus'?allMuscles:null})
  showLegend=mode!=='bones'&&!only
 }
 function update(frame,p,t){
  current=p
  const side=getSide(),baselineData=baseline(p)
  const now=frame.simulation.recruitment
  const refs={}
  frame.muscleView=anatomy.colorMode(diff)
  frame.tensionColorsBySide={}
  for(const s of ['l','r']){
   const a=now[s],b=refs[s]=model.muscleAt(baselineData.p,t,s,baselineData.options)
   const colors=frame.tensionColorsBySide[s]={}
   for(const g of groups){
    g.meshes.forEach((mesh,j)=>{
     if(!a.y||diff&&!b.y){colors[mesh]=neutral;return}
     const indices=g.meshes.length===1?g.indices:[g.indices[j]]
     const sum=r=>indices.reduce((v,i)=>v+r.y[i],0)
     const force=sum(a)
     colors[mesh]=diff?deltaTint(compareValues(force,sum(b),'N').ratio):forceTint(force/(scale*indices.length))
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
  legend.hidden=!showLegend||frame.muscleView==='atlas'
  legend.classList.toggle('delta',diff)
  legend.firstElementChild.textContent=diff?'对比基准':'主动张力'
  legend.lastElementChild.textContent=diff?'下降 → 上升':'低 → 高'
  cells.forEach((btn,i)=>{
   btn.hidden=i>=5&&!expanded&&chosen!==i
   btn.classList.toggle('active',chosen===i)
   const x=a.sums?.[i],y=b.sums?.[i],delta=x-y
   const [,before,after,change]=btn.children
   before.textContent=fmt(y);after.textContent=fmt(x)
   const {ratio,text}=compareValues(x,y,'N')
   change.textContent=text
   change.title=Number.isFinite(delta)?fmt(delta)+' N':'无可比结果'
   change.className=!ratio?'':ratio>0?'pos':'neg'
  })
  if(!details.hidden){
   const g=groups[chosen]
   details.innerHTML='<strong>'+g.label+' · 各束主动张力</strong>'+g.indices.map(i=>
    '<div>'+bundles[i]+'<span>'+fmt(a.y?.[i])+' N</span></div>').join('')+
    (a.x?'<div>单侧最高激活<span>'+fmt(100*Math.max(...a.x))+'%</span></div>':'')+
    '<small>颜色按每束 '+scale+' N 的固定标尺显示，白色肌腱不参与着色。仅估算杠铃静载，忽略体重与惯性。</small>'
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
 const annotate=mountAnnotations($('#legPin'))
 function projectLabel(view,frame,project,w,h,hidden){
  const side=getSide(),g=groups[chosen],result=frame.simulation.recruitment[side]
  const marks=hidden||getMode()==='bones'?[]:[{
    name:(side==='l'?'左':'右')+' · '+g.label,meshes:g.meshes,text:fmt(result.sums?.[chosen])+' N'
  }]
  annotate(marks,[side],project,w,h,view.layers.anchor)
 }
 return {metrics,update,choose,layers,restore,trajectory,projectLabel,
  options:()=>settings,extras:()=>({recruitment:{...settings}}),
  unSolo(){solo=false},
  reset(){
   anatomy.reset();restore(readExtra({}));ref.value='default';chosen=0;expanded=solo=diff=false
   details.hidden=true;$('#legExperiments').open=false
  }}
}
