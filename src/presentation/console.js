import {addFields} from './controls.js'

// The dock and the Pro panel share descriptors, edit transactions and undoable presets.
export function mountConsole(motion,edit,getSide,$){
 const panel=$('#loadsPanel'),personal=$('#personal')
 if(!panel||!personal)return
 const host=document.createElement('details')
 host.className='proPose'
 host.innerHTML='<summary>动作参数</summary>'
 const sides=motion.fields.some(f=>f.scope==='side')
 if(sides){
  const selector=document.createElement('select')
  selector.setAttribute('aria-label','调整侧别')
  for(const [value,label] of [['both','双侧同步'],['l','仅左侧'],['r','仅右侧']])selector.add(new Option(label,value))
  selector.onchange=()=>$('[data-side="'+selector.value+'"]').click()
  host.append(selector)
 }
 const groups=new Map()
 for(const f of motion.fields){
  if(groups.has(f.group))continue
  const group=document.createElement('div')
  const h=document.createElement('h3')
  h.textContent=motion.display.groups.find(g=>g.id===f.group)?.label??f.group
  groups.set(f.group,group);host.append(h,group)
 }
 personal.before(host)
 const sync=addFields(motion.fields,edit,getSide,{prefix:'pro-',groups})
 panel.querySelector('.inspectTitle h2').textContent='参数控制台'
 host.open=true
 personal.open=false
 return (p,side,slider)=>{
  if(sides)host.querySelector('select').value=side
  sync(p,side,slider)
 }
}
