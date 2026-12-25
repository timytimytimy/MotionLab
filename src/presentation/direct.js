import {dragAxis,dragValue} from './drag.js'

export function directEdit({signal,$,motion,model,scene,vis,pause,draw}){
  const {anchor,parts,instant}=motion.display
  const pins=[],fields=Object.fromEntries(motion.fields.map(f=>[f.key,f]))
  const axis=$('#axis'), fine=$('#precision'), dock=$('#direct')
  let p,side,t,part=null,drag=null,visible=true
  const comparing=()=>$('#compare').classList.contains('active')
  const param=()=>fields[axis.value]
  const chosenKey=name=>name===part?axis.value:parts[name].keys[0]
  const preview=$('#dragValue')
  const panel=$('aside'), more=$('#moreSettings')
  panel.id='allSettings'
  more.setAttribute('aria-controls',panel.id)
  function advanced(open){
    panel.hidden=!open
    more.setAttribute('aria-expanded',String(open))
  }
  advanced(false)
  more.onclick=()=>advanced(panel.hidden)
  const hide=document.createElement('button')
  hide.textContent='收起'
  hide.onclick=()=>advanced(false)
  $('.title').append(hide)
  $('#quickPreset').innerHTML=$('#preset').innerHTML
  $('#quickPreset').onchange=e=>{
    $('#preset').value=e.target.value
    $('#preset').dispatchEvent(new Event('change'))
  }
  function updateFine(){
    if(!part)return
    const {key,min,max,step,scope,label}=param()
    const input=$('#'+key)
    $('#editSide').hidden=scope!=='side'
    $('#editSide').value=side
    Object.assign(fine,{min,max,step,value:input.value})
    fine.setAttribute('aria-label',label+'精调')
    fine.style.setProperty('--v',input.style.getPropertyValue('--v'))
    const mixed=scope==='side'&&side==='both'&&p.l[key]!==p.r[key]
    $('#fineValue').textContent=mixed?'左右异':$('#v-'+key).textContent
    $('#fineValue').title=$('#v-'+key).textContent
    $('#stepDown').disabled=+input.value<=min
    $('#stepUp').disabled=+input.value>=max
  }
  function apply(value){
    const input=$('#'+axis.value)
    if(+input.value===value && !(param().scope==='side'&&side==='both'&&p.l[axis.value]!==p.r[axis.value]))return
    input.value=value
    input.dispatchEvent(new Event('input'))
  }
  function step(sign){
    const {min,max,step}=param()
    apply(Math.max(min,Math.min(max,+fine.value+step*sign)))
  }
  $('#stepDown').onclick=()=>step(-1)
  $('#stepUp').onclick=()=>step(1)
  fine.oninput=()=>apply(fine.valueAsNumber)
  $('#editSide').onchange=e=>$('[data-side="'+e.target.value+'"]').click()
  axis.onchange=()=>{updateFine();draw()}
  function focus(name){
    if(name&&comparing())$('#compare').click()
    if(name!==part){
      part=name
      axis.replaceChildren(...(part?parts[part].keys.map(k=>new Option(fields[k].label,k)):[]))
    }
    for(const button of $('#parts').children)
      button.setAttribute('aria-pressed',String(button.dataset.part===name))
    $('#fine').hidden=!part
    $('#intro').hidden=!!part
    dock.classList.toggle('editing',!!part)
    updateFine()
  }
  function close(){focus(null)}
  $('#doneEdit').onclick=()=>{close();draw()}
  $('#pinSwitch').onclick=()=>{
    visible=!visible
    $('#pinSwitch').setAttribute('aria-pressed',String(visible))
    draw()
  }
  let down
  $('canvas').addEventListener('pointerdown',e=>{down=e.isPrimary?[e.clientX,e.clientY]:null})
  $('canvas').addEventListener('pointerup',e=>{
    if(part&&down&&Math.hypot(e.clientX-down[0],e.clientY-down[1])<4){close();draw()}
    down=null
  })
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&!drag&&!$('dialog[open]')){
      if(!panel.hidden)advanced(false)
      else{close();draw()}
    }
  },{signal})
  function tangent(name,s){
    const {key,min,max,scope}=param()
    const seed=+fine.value
    const lo=Math.max(min,seed-4),hi=Math.min(max,seed+4)
    const at=value=>{
      const test={...p,l:{...p.l},r:{...p.r}}
      if(scope==='global')test[key]=value
      else for(const target of side==='both'?['l','r']:[side])test[target][key]=value
      return scene.project(anchor((model.geometry??model.solve)(test,t),name,s,key))
    }
    return dragAxis(at(lo),at(hi),hi-lo)
  }
  function begin(e,pin){
    if(e.button!==0||!e.isPrimary||drag)return
    e.preventDefault()
    const {el,name,s}=pin
    el.setPointerCapture(e.pointerId)
    focus(name)
    if(param().scope==='side'&&side!=='both'&&side!==s)$('[data-side="'+s+'"]').click()
    const direction=tangent(name,s)
    drag={pin,id:e.pointerId,x:e.clientX,y:e.clientY,seed:+fine.value,direction}
    el.classList.add('moving')
    el.style.setProperty('--dir',Math.atan2(direction.y,direction.x)+'rad')
    draw()
  }
  function move(e){
    if(!drag||e.pointerId!==drag.id)return
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y
    if(!drag.started&&Math.hypot(dx,dy)<4)return
    // Only a direct drag on the moving body needs a fixed projection.
    if(!drag.started)pause()
    drag.started=true
    apply(dragValue(drag.direction,dx,dy,drag.seed,param()))
    const r=$('.stage').getBoundingClientRect()
    preview.hidden=false
    preview.textContent=param().label+'  '+$('#fineValue').textContent
    preview.style.left=Math.max(85,Math.min(r.width-85,e.clientX-r.left))+'px'
    preview.style.top=Math.max(12,Math.min(r.height-40,e.clientY-r.top-58))+'px'
  }
  function end(e){
    if(!drag||e.pointerId!==drag.id)return
    drag.pin.el.classList.remove('moving')
    drag=null
    preview.hidden=true
    draw()
  }
  for(const [name,def] of Object.entries(parts)){
    const btn=document.createElement('button')
    btn.dataset.part=name
    btn.textContent=def.name
    btn.onclick=()=>{focus(part===name?null:name);draw()}
    $('#parts').append(btn)
    for(const s of def.single?['l']:['l','r']){
      const el=document.createElement('button')
      const stem=document.createElement('i')
      $('#pins').append(stem)
      const pin={name,s,el,stem}
      pins.push(pin)
      el.dataset.pin=name
      el.dataset.limb=s
      el.title=(def.single?'':s==='l'?'左':'右')+def.name
      el.setAttribute('aria-label',el.title+'，拖动粗调或点选精调')
      el.onpointerdown=e=>begin(e,pin)
      el.onpointermove=move
      el.onpointerup=el.onpointercancel=el.onlostpointercapture=end
      el.onclick=e=>{if(!e.detail&&!e.pointerType){focus(name);draw()}}
      $('#pins').append(el)
    }
  }
  scene.onProjection?.((pose,project,w,h)=>{
    if(pose.personal||pose.preview){for(const {el,stem} of pins)el.hidden=stem.hidden=true;return}
    const taken=[]
    const priority=pin=>pin.s===side?1:0
    const hideAll=!visible||comparing()
    for(const pin of [...pins].sort((a,b)=>priority(b)-priority(a))){
      const {name,s,el}=pin
      const key=chosenKey(name)
      const {x,y}=project(anchor(pose,name,s,key))
      const selected=name===part&&(side==='both'||s===side||fields[key].scope==='global')
      // Offset overlapping markers and connect them to their real joint.
      const {stem}=pin
      stem.hidden=true
      const occupied=taken.find(pt=>Math.hypot(x-pt.x,y-pt.y)<31)
      const duplicate=occupied?.name===name
      el.hidden=drag?.pin!==pin&&(hideAll||parts[name].hidden?.(vis)||duplicate||
        x<10||x>w-10||y<10||y>h-10)
      if(el.hidden)continue
      let px=x,py=y
      if(occupied){
        const angle=Math.atan2(y-occupied.y,x-occupied.x)
        for(const a of [0,1,-1,2,-2,3]){
          const dx=36*Math.cos(angle+a),dy=36*Math.sin(angle+a)
          if(x+dx<16||x+dx>w-16||y+dy<16||y+dy>h-16||
            taken.some(pt=>Math.hypot(x+dx-pt.x,y+dy-pt.y)<31))continue
          px=x+dx;py=y+dy
          stem.hidden=false
          stem.style.transform='translate('+x+'px,'+y+'px) rotate('+(angle+a)+'rad)'
          break
        }
      }
      taken.push({x:px,y:py,name})
      el.setAttribute('aria-pressed',String(selected))
      el.style.transform='translate('+Math.round(px)+'px,'+Math.round(py)+'px)'
      el.dataset.title=el.title+' · '+fields[key].label
    }
  })
  return {
    close,
    sync(params,which){
      p=params;side=which
      $('#quickPreset').value=$('#preset').value
      $('#quickPreset').title=$('#presetHint').textContent
      updateFine()
    },
    frame(pose){
      t=pose.t
      $('#instant').textContent=instant?.(pose,vis)??''
      const previewing=comparing()
      dock.classList.toggle('previewing',previewing)
      $('#intro').textContent=previewing?'正在对比默认动作':visible?'拖动圆点粗调，点选部位精调':'选择部位精调，点「选点」显示控制点'
    }
  }
}
