import {mountAnatomy,mountLayers} from './layers.js'
import {mountSeries} from './series.js'
import {standardView,zoomStep} from '../render/view.js'
import {directEdit} from './direct.js'

export function mountStandard(ctx){
  const {$,all,active,draw,motion,body,avatarFactory,createView=standardView,equipment}=ctx
  const d=motion.display??{},model=motion.createModel(body)
  const scene=createView($('canvas'),()=>active('[data-cam]',()=>false),avatarFactory,{display:d,equipment})
  const series=mountSeries(ctx,model)
  const muscles=d.muscles??[],objects=d.objects??[]
  const vis=Object.fromEntries(objects.map(x=>[x.id,!!x.visible]))
  const groups=new Set()
  const host=document.createElement('div')
  host.dataset.anatomyLayers=''
  const refresh=()=>{paint();draw()}
  const layers=d.stageControls?mountLayers(ctx,$('#layers'),$('#layerPanel'),refresh):
    mountAnatomy(host,refresh,{tension:false})
  let mode='muscles',camera=d.cameras?.[0]?.id
  function paint(){
    if(!d.stageControls)return layers.apply(scene,{mode:groups.size?'focus':'bones',groups:[...groups]})
    const visible=mode==='focus'?new Set([...groups].flatMap(i=>muscles[i].meshes)):null
    layers.apply(scene,{mode,visible})
    active('[data-mode]',b=>b.dataset.mode===mode)
  }
  if(d.stageControls){
    $('#deltaTools').hidden=$('#hint').hidden=true
    for(const b of all('[data-mode]'))b.onclick=()=>{mode=b.dataset.mode;refresh()}
    $('#plus').onclick=()=>scene.zoom(zoomStep)
    $('#minus').onclick=()=>scene.zoom(1/zoomStep)
    $('#fit').onclick=()=>all('[data-cam]').find(b=>b.dataset.cam===camera)?.click()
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
      if(visible??d.stageControls)groups.add(i)
      block.append(choice(label,groups.has(i),on=>{if(on)groups.add(i);else groups.delete(i);if(d.stageControls)mode='focus';paint()}))
    })
    for(const obj of objects)block.append(choice(obj.label,vis[obj.id],on=>{vis[obj.id]=on}))
    if(muscles.length&&!d.stageControls)block.append(host)
    $('aside .scroll').append(block)
  }
  paint()
  for(const button of all('[data-cam]'))button.onclick=()=>{
    camera=button.dataset.cam
    scene.setView(camera)
    active('[data-cam]',el=>el===button)
  }
  const direct=d.parts?directEdit({...ctx,model,scene,vis}):null
  return {
    stage:{scene,layers,paint,present:frame=>scene.update(frame,vis)},
    resize:scene.resize,dispose:scene.dispose,
    sync:direct?.sync,reset(){direct?.close()},
    renderTrial(f){scene.update(f,vis)},
    render(p,t){
      const frame=model.solve(p,t)
      direct?.frame(frame)
      series?.(p,t)
      scene.update(frame,vis)
      return frame
    }
  }
}
