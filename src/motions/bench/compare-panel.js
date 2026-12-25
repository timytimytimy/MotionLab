import {postureRegions} from '../../core/muscle-groups.js'
import {mountAnnotations} from '../../presentation/annotations.js'
import {effortPanel} from './effort-panel.js'
import {supportsTension} from './tension.js'
import {mountInspector,mountMuscles,comparisonHeader,comparisonRow,drawRow} from '../../presentation/inspector.js'
import {comparable,sourceLabel,mainKeys,extraKeys,jointKeys,label,unit,value,difference,differenceColors,estimate,targets} from './comparison.js'
import {makeChart} from './compare-chart.js'

export function makeComparison({$,layers,motion,base,model,scene,vis,draw,pause,jump,edit,analysis,heat,choose}){
  const panel=$('#loadsPanel'),plot=makeChart($,jump)
  const region=$('#heatRegion'),notes=$('#annotations'),annotate=mountAnnotations(notes)
  const rows={},syncEffort=effortPanel($,edit,vis,draw)
  let reference=base,latest,selected=null,previous='',marks=[]
  const inspector=mountInspector({$,motion,base,edit,draw},layers,{
    example,
    onLayout(on){
      vis.joint=selected=null
      if(!on)for(const role of ['reference','otherReference'])model.source?.stop?.(role)
    }
  })
  $('#foldGraph').onclick=()=>{plot.expand($('#graphBody').hidden);draw()}
  $('#isolateEffort').onclick=()=>{$('#refPose').value='unlimited';draw()}
  function focus(key){
    plot.expand(true)
    if(jointKeys.includes(key)){
      selected=key
      vis.joint=key
    }else{
      selected=vis.joint=null
      choose(key)
    }
    draw()
  }
  const groups=[...mainKeys,...extraKeys].map(id=>({id,label:label(id),meshes:targets(id)}))
  const list=mountMuscles($,postureRegions(motion,groups),key=>{
    const child=['0','1'].includes(key)
    return {title:child?label(key).split(' · ')[1]:label(key).replace(' · ',''),child}
  },focus)
  Object.assign(rows,list.rows)
  comparisonHeader($('#jointRows'))
  for(const key of jointKeys)rows[key]=comparisonRow($('#jointRows'),key,label(key),focus)
  function reset(){
    inspector.reset()
    selected=vis.joint=null
  }
  function example(){
    pause()
    reset()
    inspector.setDiff(true)
    heat.defaults()
    $('#preset').value='neutralScapula'
    $('#preset').dispatchEvent(new Event('change'))
    choose('2')
    plot.expand(true)
    list.expand(false)
    panel.scrollTop=0
    jump(.82)
  }
  function ready(){
    inspector.layout(true)
    if(new URLSearchParams(location.search).get('compare')==='scapula')example()
    else draw()
  }
  function update(p,pose,result){
    const {open,diff}=inspector
    latest=p
    marks=[]
    notes.hidden=true
    if(result){
      pose.muscleView=layers.colorMode(open&&diff,result.error)
      if(layers.atlas||open&&diff)$('#heatScale').hidden=true
      if(layers.atlas)$('#heatSource').textContent='解剖原色 · '+$('#heatSource').textContent
    }
    inspector.update(p,pose,!!result)
    if(!open)return
    syncEffort(p,analysis.kg)
    const baselinePose=inspector.baseline
    reference=baselinePose.id==='unlimited'?(p.effort?{...p,effort:{...p.effort,capacity:100}}:p):baselinePose.p
    const {heatLevel:level,heatShift:shift,strength}=heat.settings()
    const opts={kg:analysis.kg,side:vis.arm,level,shift,strength,model,supported:supportsTension(pose.bodyId)}
    const now={heat:result||{},torque:pose.moments[vis.arm]}
    const baseline=estimate(reference,pose.t,opts)
    const muscles=!!result
    if(previous!==region.value){
      selected=vis.joint=null
      previous=region.value
      list.reveal(previous)
    }
    const key=selected||(muscles?region.value:'S')
    const provisional=result?.unverified||baseline.heat.unverified
    const suppress=opts.suppress=muscles&&!comparable(result,baseline.heat)
    const issue=result?.error?'当前 · '+result.error:baseline.heat.error?'基准 · '+baseline.heat.error:provisional?'跨姿态估算仅供参考，暂停肌肉差值和着色':suppress?'正在补算，暂不判断升降':''
    const unitNote=$('#tensionUnit')
    const approximate=!issue&&(result?.interpolated||baseline.heat.interpolated)
    const liveLabel=sourceLabel(result),baseLabel=sourceLabel(baseline.heat)
    unitNote.textContent=(vis.arm==='l'?'左':'右')+' · N · '+(liveLabel===baseLabel?liveLabel:'基准 '+baseLabel+' / 当前 '+liveLabel)
    unitNote.title=[result?.source==='opensim-wasm'?'OpenSim WASM · 最近一次求解 '+result.solveMs+' ms · '+result.samples+' 个曲线采样点':'',approximate?'当前或基准使用邻近姿势插值。不同肌群误差不同，微小差值可能来自插值。':''].filter(Boolean).join(' · ')
    const quality=$('#quality')
    $('#heatOnly').disabled=!!selected && $('#heatOnly').getAttribute('aria-pressed')!=='true'
    quality.hidden=!issue
    quality.textContent=issue
    $('#basisNote').textContent=(muscles?'单侧估算'+(pose.t<.46?' · 下放按同深度估算':'')+' · ':'')+'外力矩不代表关节压力'
    if(diff&&muscles){
      pose.tensionColors=suppress?{}:differenceColors(now,baseline)
      if(result.otherHeat||baseline.otherHeat){
        const a=result.otherHeat??result,b=baseline.otherHeat??baseline.heat
        const colors=comparable(a,b)?differenceColors({heat:a},{heat:b}):{}
        pose.tensionColorsBySide={[vis.arm]:pose.tensionColors,[vis.arm==='l'?'r':'l']:colors}
      }
    }
    for(const [k,row] of Object.entries(rows)){
      drawRow(row,value(now,k),value(baseline,k),unit(k),k===key,suppress&&!jointKeys.includes(k))
    }
    plot.update(key,p,reference,pose.t,opts,...(suppress&&!jointKeys.includes(key)?[null,null]:[value(now,key),value(baseline,key)]))
    if(!muscles||selected||result.error||diff&&issue)return
    pose.focusMuscles=targets(key)
    const ids=diff&&['2','major'].includes(key)?[key,key==='2'?'major':'2']:[key]
    marks=ids.map(k=>({mesh:k==='major'?targets('1')[0]:targets(k)[0],name:label(k),...(diff?difference(value(now,k),value(baseline,k),k):{ratio:0,text:(value(now,k)??0).toFixed(1)+' N'})})).filter(m=>m.mesh&&m.ratio!==null)
  }
  scene.onNotes?.((project,w,h,anchor)=>{
    if(!marks.length||!anchor||w<340||h<225){notes.hidden=true;return}
    notes.hidden=false
    const clamp=(n,a,b)=>Math.max(a,Math.min(b,n))
    const levels=[]
    Array.from(notes.children).forEach((item,i)=>{
      item.hidden=true
      const m=marks[i]
      if(!m||w<470&&i===1)return
      const positions=m.joint?[project(m.joint)]:(m.side?[m.side]:latest?.effort||reference.effort?[vis.arm]:['l','r']).map(s=>anchor(m.mesh,s)).filter(Boolean).map(project).sort((a,b)=>a.x-b.x)
      if(!positions.length)return
      const point=i?positions.at(-1):positions[0]
      const {x,y}=point
      if(x<0||x>w||y<0||y>h+20)return
      const [line,tag]=item.children
      item.hidden=false
      tag.innerHTML=m.name+' <b class="'+(m.ratio>0?'up':m.ratio<0?'down':'')+'">'+m.text+'</b>'
      const width=tag.offsetWidth
      const right=marks.length>1?i===1:x<w*.5
      const tx=clamp(x+(right?1:-1)*Math.min(w*.15,145)+(right?0:-width),16,w-width-16)
      let ty=clamp(y-h*.19,w<470?84:104,h-65)
      if(levels.some(v=>Math.abs(v.ty-ty)<38&&Math.abs(v.tx-tx)<width+10))ty+=42
      levels.push({tx,ty})
      tag.style.transform='translate('+tx+'px,'+(ty-16)+'px)'
      const dx=clamp(x,tx+6,tx+width-6)-x,dy=ty-y
      line.style.width=Math.hypot(dx,dy)+'px'
      line.style.transform='translate('+x+'px,'+y+'px) rotate('+Math.atan2(dy,dx)+'rad)'
    })
  })
  return {ready,update,reset,motorMark(mark){marks=mark?[mark]:[]}}
}
