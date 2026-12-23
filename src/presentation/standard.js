import {mountSurface} from './surface.js'
import {mountSeries} from './series.js'
import {standardView} from '../render/view.js'
import {directEdit} from './direct.js'

export function mountStandard(ctx){
  const {$,all,active,draw,motion,body,avatarFactory,createView=standardView,equipment}=ctx
  const d=motion.display??{},model=motion.createModel(body)
  const scene=createView($('canvas'),()=>active('[data-cam]',()=>false),avatarFactory,{display:d,equipment})
  const series=mountSeries(ctx,model)
  const muscles=d.muscles??[],objects=d.objects??[]
  const vis=Object.fromEntries(objects.map(x=>[x.id,!!x.visible]))
  const groups=new Set()
  const surfaceHost=document.createElement('div')
  const surface=mountSurface(surfaceHost,()=>{paint();draw()})
  let tendons=true
  function paint(){
    scene.layers(groups.size?'focus':'bones',[...groups],null,surface([],groups.size>0),null,{tendons})
  }
  function choice(label,initial,toggle){
    const row=document.createElement('label')
    const box=document.createElement('input')
    box.type='checkbox'
    box.checked=initial
    box.onchange=()=>{toggle(box.checked);draw()}
    row.append(box,label)
    return row
  }
  if(muscles.length||objects.length){
    const block=document.createElement('section')
    block.className='group displayOptions'
    const title=document.createElement('h3')
    title.textContent='图层'
    block.append(title)
    muscles.forEach(({label,visible},i)=>{
      if(visible)groups.add(i)
      block.append(choice(label,!!visible,on=>{if(on)groups.add(i);else groups.delete(i);paint()}))
    })
    if(muscles.length)block.append(choice("肌腱与腱膜示意",tendons,on=>{tendons=on;paint()}))
    for(const obj of objects)block.append(choice(obj.label,vis[obj.id],on=>{vis[obj.id]=on}))
    if(muscles.length)block.append(surfaceHost)
    $('aside .scroll').append(block)
  }
  paint()
  for(const button of all('[data-cam]'))button.onclick=()=>{
    scene.setView(button.dataset.cam)
    active('[data-cam]',el=>el===button)
  }
  const direct=d.parts?directEdit({...ctx,model,scene,vis}):null
  return {
    resize:scene.resize,dispose:scene.dispose,
    sync:direct?.sync,reset(){direct?.close()},
    render(p,t){
      const frame=model.solve(p,t)
      direct?.frame(frame)
      series?.(p,t)
      scene.update(frame,vis)
      return frame
    }
  }
}
