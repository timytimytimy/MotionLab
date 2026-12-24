import {mountAnnotations} from '../../presentation/annotations.js'
import {effortPanel} from './effort-panel.js'
import {supportsTension} from './tension.js'
import {quickFields} from '../../core/descriptors.js'
import {comparable,sourceLabel,mainKeys,extraKeys,jointKeys,label,unit,value,difference,differenceColors,estimate,targets} from './comparison.js'
import {makeChart} from './compare-chart.js'

export function makeComparison({$,layers,motion,base,model,scene,vis,draw,pause,jump,edit,analysis,heat,choose}){
  const panel=$('#loadsPanel'),graph=$('#compareGraph'),plot=makeChart($,jump)
  const ref=$('#refPose'),range=$('#scapRange'),delta=$('#deltaToggle'),toggle=$('#foldPanel')
  const rows={},header='<div class="cmpHeader"><span>部位</span><span>基准</span><span>当前</span><span>变化</span></div>'
  const region=$('#heatRegion'),actions=$('#heatActions'),arm=$('#armChoice'),load=$('#fixedLoad')
  const quick=$('#quickPreset'),bar=$('header'),tools=$('#deltaTools')
  const notes=$('#annotations'),annotate=mountAnnotations(notes),axis=$('#quickAxis')
  const syncEffort=effortPanel($,edit,vis,draw)
  const axes=quickFields(motion)
  for(const field of axes)axis.add(new Option(field.label,field.key))
  const currentAxis=()=>axes[axis.selectedIndex]
  const configure=()=>{
    const field=currentAxis()
    const {min,max}=field
    Object.assign(range,{min,max,step:field.step})
    range.setAttribute('aria-label',field.aria??field.label)
    const mid=Math.floor((min+max)/2)
    Array.from($('#scapBox .ticks').children).forEach((item,i)=>{
      item.textContent=[min,mid,max][i]+field.unit
    })
  }
  axis.onchange=()=>{configure();draw()}
  configure()
  let open=false,diff=false,reference=base,latest,selected=null,previous='',snapshot,marks=[]
  $('main').append(panel)
  const enter=document.createElement('button')
  enter.id='showPanel'
  enter.textContent='负荷对比'
  enter.onclick=()=>{layout(true);draw()}
  bar.querySelector('.grow').before(enter)
  const editButton=document.createElement('button')
  editButton.textContent='编辑动作'
  editButton.id='editMode'
  editButton.onclick=()=>{layout(false);draw()}
  const restoreControl=(el)=>{
    const hole=document.createComment(el.id||el.className)
    el.before(hole)
    return ()=>hole.after(el)
  }
  const restore=[load,arm,quick,$('#heatOnly'),$('#heatDetails')].map(restoreControl)
  function layout(on){
    open=on
    if(!on)for(const role of ['reference','otherReference'])model.source?.stop?.(role)
    document.body.classList.toggle('inspecting',on)
    enter.hidden=on
    panel.hidden=tools.hidden=graph.hidden=!on
    if(on){
      if(!$('#allSettings').hidden)$('#moreSettings').click()
      vis.joint=null
      if($('#compare').classList.contains('active'))$('#compare').click()
      bar.querySelector('.grow').before(quick)
      bar.querySelector('.grow').after(load)
      $('#torqueHeading').append(arm)
      actions.append($('#heatOnly'),$('#heatDetails'))
      $('#hint').before(editButton)
    }else{
      $('#heatOnly').disabled=false
      editButton.remove()
      for(const restoreEl of restore)restoreEl()
      vis.joint=null
      selected=null
    }
    updateDelta()
  }
  layers.onAtlasChange(()=>{diff=false;updateDelta()})
  function updateDelta(){
    if(diff)layers.clearAtlas()
    delta.setAttribute('aria-pressed',String(diff))
    $('#deltaKey').hidden=!diff
  }
  toggle.onclick=()=>{layout(false);draw()}
  delta.onclick=()=>{diff=!diff;updateDelta();draw()}
  $('#foldGraph').onclick=()=>{plot.expand($('#graphBody').hidden);draw()}
  for(const id of motion.menu.flatMap(group=>group.ids).filter(id=>id!=='custom')){
    ref.add(new Option(motion.presets[id].name,id))
  }
  ref.add(new Option('同姿态 · 无限制','unlimited'))
  $('#isolateEffort').onclick=()=>{ref.value='unlimited';draw()}
  ref.onchange=()=>{
    if(ref.value==='unlimited'){draw();return}
    reference=ref.value==='snapshot'?snapshot:motion.makePreset(ref.value)
    draw()
  }
  $('#capturePose').onclick=()=>{
    snapshot=structuredClone(latest)
    if(!ref.querySelector('[value=snapshot]'))ref.add(new Option('已保存的姿势','snapshot'))
    ref.value='snapshot'
    ref.onchange()
  }
  range.oninput=()=>{
    // Parameter edits preserve the colour mode selected by the user.
    const k=axis.value,v=range.valueAsNumber
    edit(p=>{
      if(k in p)p[k]=v
      else for(const s of ['l','r']){
        if(currentAxis().set)currentAxis().set(p[s],v)
        else p[s][k]=v
      }
    },k)
  }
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
  function build(id,keys){
    const container=$(id)
    if(id!=='#otherRows')container.innerHTML=header
    for(const key of keys){
      const row=document.createElement('button')
      row.dataset.metric=key
      row.className='cmpRow'
      const child=['0','1'].includes(key)
      if(child)row.classList.add('subRow')
      row.innerHTML='<span>'+(child?label(key).split(' · ')[1]:label(key).replace(' · ',''))+'</span><span></span><span></span><strong></strong>'
      row.onclick=()=>focus(key)
      rows[key]=row
      container.append(row)
    }
  }
  build('#muscleRows',mainKeys)
  build('#otherRows',extraKeys)
  build('#jointRows',jointKeys)
  const more=$('#allMuscles')
  function expandList(v){
    more.setAttribute('aria-expanded',String(v))
    $('#otherRows').hidden=!v
    more.textContent=v?'收起肌群':'全部肌群'
  }
  more.onclick=()=>{expandList($('#otherRows').hidden);draw()}
  function reset(){
    axis.selectedIndex=0
    configure()
    ref.value=motion.initial
    reference=base
    selected=vis.joint=null
    layers.clearAtlas()
    diff=false
    updateDelta()
  }
  function example(){
    pause()
    reset()
    diff=true
    heat.defaults()
    $('#preset').value='neutralScapula'
    $('#preset').dispatchEvent(new Event('change'))
    updateDelta()
    choose('2')
    plot.expand(true)
    expandList(false)
    panel.scrollTop=0
    jump(.82)
  }
  $('#examplePose').onclick=example
  function ready(){
    layout(true)
    if(new URLSearchParams(location.search).get('compare')==='scapula')example()
    else draw()
  }
  function update(p,pose,result){
    latest=p
    marks=[]
    notes.hidden=true
    if(result){
      pose.muscleView=layers.colorMode(open&&diff,result.error)
      if(layers.atlas||open&&diff)$('#heatScale').hidden=true
      if(layers.atlas)$('#heatSource').textContent='解剖原色 · '+$('#heatSource').textContent
    }
    if(!open)return
    syncEffort(p,analysis.kg)
    if(ref.value==='unlimited')reference=p.effort?{...p,effort:{...p.effort,capacity:100}}:p
    const {heatLevel:level,heatShift:shift,strength}=heat.settings()
    const opts={kg:analysis.kg,side:vis.arm,level,shift,strength,model,supported:supportsTension(pose.bodyId)}
    const now={heat:result||{},torque:pose.moments[vis.arm]}
    const baseline=estimate(reference,pose.t,opts)
    const muscles=!!result
    $('#atlasKey').hidden=!layers.atlas
    $('#muscleKey').hidden=pose.muscleView!=='heat'||!muscles
    $('#muscleCompare').hidden=tools.hidden=!muscles
    if(previous!==region.value){
      selected=vis.joint=null
      previous=region.value
      if(extraKeys.includes(previous))expandList(true)
    }
    const key=selected||(muscles?region.value:'S')
    const k=axis.value
    const global=k in p
    const field=currentAxis()
    const read=s=>field.read?.(p,pose,s)??(global?p[k]:p[s][k])
    const r=read('r'),l=read('l')
    const suffix=field.unit
    const fmt=n=>Number(n.toFixed(1))+suffix
    $('#scapKind').textContent=global?'':r!==l?'左 / 右':(field.kind?.(p)??'双侧')
    $('#scapValue').textContent=r===l?fmt(r):fmt(l)+' / '+fmt(r)
    range.value=Math.round((r+l)/2)
    range.style.setProperty('--v',100*(range.valueAsNumber-range.min)/(range.max-range.min)+'%')
    range.setAttribute('aria-valuetext',$('#scapValue').textContent)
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
      if($('#otherRows').hidden&&extraKeys.includes(k))continue
      const a=value(now,k),b=value(baseline,k),{text,ratio}=suppress&&!jointKeys.includes(k)?{text:"—",ratio:null}:difference(a,b,k)
      const digits=unit(k)==='N'?1:2
      const [,refOut,curOut,change]=row.children
      const number=n=>Number.isFinite(n)?n.toFixed(digits):'—'
      refOut.textContent=number(b)
      curOut.textContent=number(a)
      row.setAttribute('aria-pressed',String(k===key))
      change.textContent=text
      change.className=ratio>0?'up':ratio<0?'down':''
      change.style.setProperty('--change',Math.min(100,Math.abs(ratio||0)*400)+'%')
      row.title=ratio==null?'缺少对比数据':label(k)+' · 差值 '+(ratio===0?number(0):(a>b?'+':'')+number(a-b))+' '+unit(k)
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
      const positions=m.joint?[project(m.joint)]:(latest?.effort||reference.effort?[vis.arm]:['l','r']).map(s=>anchor(m.mesh,s)).filter(Boolean).map(project).sort((a,b)=>a.x-b.x)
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
  return {ready,update,reset}
}
