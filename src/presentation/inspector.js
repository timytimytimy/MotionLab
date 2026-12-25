import {quickFields} from '../core/descriptors.js'
import {compareValues} from './difference.js'

// Bind the same field descriptors and edit transaction as the full editor.
// Packages can narrow a range or supply a mapping for dependent/bilateral fields.
export function setQuickField(field,p,value){
  const assign=target=>{
    if(field.set)field.set(target,value)
    else target[field.key]=value
  }
  if(field.scope==='side'){assign(p.l);assign(p.r)}
  else assign(p)
}
export function axisValues(field,p,frame){
  const read=s=>field.read?.(p,frame,s)??(field.scope==='side'?p[s]:p)[field.key]
  const l=read('l'),r=read('r')
  if(field.options)return {choice:l,label:field.options.find(o=>o.value===l)?.label}
  const fmt=n=>Number(n.toFixed(1))+(field.unit??'')
  return {value:(l+r)/2,label:l===r?fmt(l):fmt(l)+' / '+fmt(r),
    kind:field.scope!=='side'?'':l!==r?'左 / 右':field.kind?.(p)??'双侧'}
}
function mountAxis({$,motion,edit,draw}){
  const axis=$('#quickAxis'),range=$('#axisRange'),choice=$('#axisChoice'),ticks=$('#axisBox .ticks')
  const fields=quickFields(motion)
  for(const field of fields)axis.add(new Option(field.label,field.key))
  const current=()=>fields[axis.selectedIndex]
  function configure(){
    const field=current()
    const {min,max,step,options}=field
    choice.hidden=!options
    range.hidden=ticks.hidden=!!options
    axis.title=field.hint??''
    const control=options?choice:range
    control.setAttribute('aria-label',field.aria??field.label)
    if(options){
      choice.replaceChildren(...options.map(o=>new Option(o.label,o.value)))
    }else{
      Object.assign(range,{min,max,step})
      const mid=min+Math.floor((max-min)/(2*step))*step
      Array.from(ticks.children).forEach((el,i)=>{el.textContent=Number([min,mid,max][i].toFixed(3))+(field.unit??'')})
    }
  }
  function change(v){
    const field=current()
    edit(p=>setQuickField(field,p,v),field.key)
  }
  choice.onchange=()=>change(current().options[choice.selectedIndex].value)
  range.oninput=()=>change(range.valueAsNumber)
  axis.onchange=()=>{configure();draw()}
  configure()
  return {
    reset(){axis.selectedIndex=0;configure()},
    update(p,frame){
      const field=current(),v=axisValues(field,p,frame)
      $('#axisKind').textContent=v.kind??''
      $('#axisValue').textContent=v.label
      if(field.options){choice.value=v.choice;return}
      range.value=v.value
      range.style.setProperty('--v',100*(range.valueAsNumber-range.min)/(range.max-range.min)+'%')
      range.setAttribute('aria-valuetext',v.label)
    }
  }
}

export function mountInspector(ctx,layers,{onLayout,extra,example}={}){
  const {$,motion,base,draw}=ctx
  const axis=mountAxis(ctx)
  const panel=$('#loadsPanel'),tools=$('#deltaTools'),toggle=$('#deltaToggle')
  const ref=$('#refPose'),bar=$('header .grow'),load=$('#fixedLoad')
  const enter=document.createElement('button')
  enter.id='showPanel'
  enter.textContent='负荷对比'
  bar.before(enter)
  const quick=$('#quickPreset')
  const sample=motion.display.inspector.example
  if(sample&&example)Object.assign($('#examplePose'),{hidden:false,textContent:sample.label,title:sample.hint,onclick:example})
  const arm=$('#armChoice'),only=$('#heatOnly'),details=$('#heatDetails')
  let open=false,diff=false,latest,reference=base,snapshot
  function layout(on){
    open=on
    if(on&&!$('#allSettings').hidden)$('#moreSettings').click()
    if(on&&$('#compare').classList.contains('active'))$('#compare').click()
    document.body.classList.toggle('inspecting',on)
    enter.hidden=on
    panel.hidden=tools.hidden=$('#compareGraph').hidden=$('#editMode').hidden=!on
    if(on){
      bar.before(quick)
      bar.after(load)
      $('#torqueHeading').append(arm)
      $('#heatActions').append(only,details)
    }else{
      $('#directTop').prepend(quick)
      const target=$('[data-edit-load]')??panel
      target.append(load)
      $('[data-edit-side]')?.append(arm)
      $('[data-edit-actions]')?.append(only,details)
      only.disabled=false
    }
    onLayout?.(on)
  }
  enter.onclick=()=>{layout(true);draw()}
  $('#foldPanel').onclick=$('#editMode').onclick=()=>{layout(false);draw()}
  function setDiff(v){
    diff=v
    if(diff)layers.clearAtlas()
    toggle.setAttribute('aria-pressed',String(diff))
    $('#deltaKey').hidden=!diff
  }
  layers.onAtlasChange(()=>setDiff(false))
  toggle.onclick=()=>{setDiff(!diff);draw()}
  for(const id of motion.menu.flatMap(g=>g.ids).filter(id=>id!=='custom'))ref.add(new Option(motion.presets[id].name,id))
  ref.add(new Option('同姿态 · 无限制','unlimited'))
  ref.value=motion.initial
  ref.onchange=()=>{
    if(ref.value!=='unlimited')reference=ref.value==='snapshot'?snapshot.p:motion.makePreset(ref.value)
    draw()
  }
  $('#capturePose').onclick=()=>{
    snapshot=structuredClone({p:latest,extra:extra?.()})
    if(!ref.querySelector('[value=snapshot]'))ref.add(new Option('已保存的姿势','snapshot'))
    ref.value='snapshot'
    ref.onchange()
  }
  return {
    layout,setDiff,
    get open(){return open},
    get diff(){return open&&diff},
    get baseline(){return {id:ref.value,p:reference,extra:ref.value==='snapshot'?snapshot.extra:null}},
    reset(){axis.reset();ref.value=motion.initial;reference=base;layers.clearAtlas();setDiff(false)},
    update(p,frame,muscles){
      latest=p
      if(!open)return
      axis.update(p,frame)
      $('#atlasKey').hidden=!layers.atlas
      $('#muscleKey').hidden=frame.muscleView!=='heat'||!muscles
      $('#muscleCompare').hidden=tools.hidden=!muscles
    }
  }
}

export function comparisonHeader(host){
  host.innerHTML='<div class="cmpHeader"><span>部位</span><span>基准</span><span>当前</span><span>变化</span></div>'
}
export function comparisonRow(host,key,label,focus,child=false){
  const row=document.createElement('button')
  row.dataset.metric=key
  row.className=child?'cmpRow subRow':'cmpRow'
  row.innerHTML='<span></span><span></span><span></span><strong></strong>'
  row.firstChild.textContent=label
  row.onclick=()=>focus(key)
  host.append(row)
  return row
}
export function drawRow(row,a,b,unit,selected,suppress=false){
  const {text,ratio}=suppress?{text:'—',ratio:null}:compareValues(a,b,unit)
  const number=n=>Number.isFinite(n)?n.toFixed(unit==='N'?1:2):'—'
  const [name,refOut,curOut,change]=row.children
  refOut.textContent=number(b)
  curOut.textContent=number(a)
  row.setAttribute('aria-pressed',String(selected))
  change.textContent=text
  change.className=ratio>0?'up':ratio<0?'down':''
  change.style.setProperty('--change',Math.min(100,Math.abs(ratio||0)*400)+'%')
  row.title=ratio==null?'缺少对比数据':name.textContent+' · 差值 '+(ratio===0?number(0):(a>b?'+':'')+number(a-b))+' '+unit
}

// Both a compact primary list with extra rows and multiple expandable
// anatomical regions are rendered by the same component. Keys stay stable
// regardless of row ordering or collapse state.
export function mountMuscles($,regions,describe,select){
  const host=$('#muscleRows'),more=$('#allMuscles'),rows={},sections=[]
  comparisonHeader(host)
  for(const {label,keys,preview=keys.length,note,expanded=false} of regions){
    const header=document.createElement('button')
    header.className='regionHeading'
    header.disabled=keys.length<=preview
    const hint=document.createElement('span')
    if(label){
      header.append(label,hint)
      host.append(header)
    }
    const items=keys.map(key=>{
      const {title,child}=describe(key)
      return rows[key]=comparisonRow(host,key,title,select,child)
    })
    const section={header,hint,items,preview,note,expanded,initial:expanded}
    sections.push(section)
    header.onclick=()=>{section.expanded=!section.expanded;sync()}
  }
  const expandable=sections.filter(s=>s.items.length>s.preview)
  const full=()=>expandable.every(s=>s.expanded)
  function sync(){
    for(const s of sections){
      const size=s.items.length
      if(size>s.preview)s.header.setAttribute('aria-expanded',String(s.expanded))
      s.hint.textContent=s.note??(s.expanded?'收起':s.preview?s.preview+' / '+size:size+' 项')
      s.items.forEach((row,i)=>{row.hidden=!s.expanded&&i>=s.preview})
    }
    more.hidden=!expandable.length
    more.setAttribute('aria-expanded',String(full()))
    more.textContent=full()?'收起肌群':'全部肌群'
  }
  function expand(on){for(const s of expandable)s.expanded=on;sync()}
  more.onclick=()=>expand(!full())
  sync()
  return {rows,expand,reset(){for(const s of sections)s.expanded=s.initial;sync()},reveal(key){
    const s=sections.find(s=>s.items.includes(rows[key]))
    if(s&&rows[key].hidden){s.expanded=true;sync()}
  }}
}
