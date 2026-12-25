import {metricText} from '../core/descriptors.js'

function append(parent,tag,text,attrs={}){
  const el=Object.assign(document.createElement(tag),attrs)
  if(text!=null)el.textContent=text
  parent.append(el)
  return el
}

// Custom slots may place groups anywhere. Undeclared HTML is never required.
export function prepareControls(motion,$){
  const d=motion.display??{}
  const panel=$('aside .scroll')
  if(motion.fields.some(f=>f.scope==='side')&&!$('[data-side]')){
    const group=append(panel,'div',null,{className:'segmented',id:'sides'})
    for(const [s,label] of [['l','左'],['both','双侧'],['r','右']])
      append(group,'button',label).dataset.side=s
  }
  for(const group of d.groups??[]){
    if(document.getElementById(group.id+'Fields'))continue
    const wrap=append(panel,'section',null,{className:'group'})
    append(wrap,'h3',group.label)
    append(wrap,'div',null,{id:group.id+'Fields'})
    if(group.hint)append(wrap,'p',group.hint,{className:'barNote'})
  }
  if(d.cameras?.length){
    const cameras=$('#cameras')??append($('.stage'),'div',null,{className:'views segmented',id:'cameras'})
    for(const [i,cam] of d.cameras.entries()){
      const button=append(cameras,'button',cam.label,{title:cam.hint??'',className:i?'':'active'})
      button.dataset.cam=cam.id
      if(cam.icon)button.dataset.i=cam.icon
    }
  }
}
export function metricRows(motion,$){
  const metrics=motion.display?.metrics??[]
  if(!metrics.length||motion.display.customMetrics)return ()=>{}
  const dual=!!motion.display.bilateralMetrics
  let body=$('#metrics')
  if(!body){
    const section=append($('aside .scroll'),'section',null,{className:'group readouts'})
    append(section,'h3','实时数据')
    const table=append(section,'table')
    const head=append(append(table,'thead'),'tr')
    for(const label of dual?['当前帧','左侧','右侧']:['指标','当前帧'])append(head,'th',label)
    body=append(table,'tbody',null,{id:'metrics'})
  }
  const cells=[]
  for(const m of metrics){
    const row=append(body,'tr')
    append(row,'td',m.label)
    for(const side of dual?['l','r']:[undefined]){
      const cell=append(row,'td',null,{id:'metric-'+m.id+(side?'-'+side:'')})
      cells.push(frame=>{cell.textContent=metricText(m,frame,side)})
    }
  }
  return frame=>{for(const update of cells)update(frame)}
}

export function addFields(fields,edit,getSide,{prefix='',groups}={}){
  const widgets=[]
  for(const f of fields){
    const {key,group,label,hint,min,max,step,scope,options,unit=''}=f
    const container=groups?.get(group)??document.getElementById(group+'Fields')
    if(!container)throw Error('缺少参数分组 '+group)
    const row=append(container,'div',null,{className:'field',title:hint??''})
    const caption=append(row,'label',label,{htmlFor:prefix+key})
    if(options){
      const select=append(row,'select',null,{id:prefix+key,className:'fieldChoice'})
      for(const option of options)select.add(new Option(option.label,option.value))
      select.onchange=()=>edit(p=>{p[key]=select.value},key)
      widgets.push(p=>{select.value=p[key]})
      continue
    }
    const out=append(caption,'output',null,{id:prefix+'v-'+key})
    const input=append(row,'input',null,{type:'range',min,max,step,id:prefix+key})
    input.oninput=()=>edit(p=>{
      const side=getSide()
      if(scope==='global')p[key]=input.valueAsNumber
      else for(const s of side==='both'?['l','r']:[side])p[s][key]=input.valueAsNumber
    },key)
    widgets.push((p,side,slider)=>{
      const value=scope==='side'?p[side==='both'?'l':side][key]:p[key]
      const mixed=scope==='side'&&side==='both'&&p.l[key]!==p.r[key]
      slider(input,mixed?(p.l[key]+p.r[key])/2:value)
      out.textContent=mixed?'左 '+p.l[key]+unit+' / 右 '+p.r[key]+unit:value+unit
    })
  }
  return (p,side,slider)=>{for(const sync of widgets)sync(p,side,slider)}
}
