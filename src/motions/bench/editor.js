import {motorPanel} from '../../presentation/motor-panel.js'
import {inversePanel} from '../../presentation/inverse-panel.js'
import {loadPanel} from '../../presentation/load-path.js'
import {compensationPanel} from '../../presentation/compensation.js'
import {benchPlan} from './compensation.js'
import {neutral} from './effort.js'
import {zoomStep} from '../../render/view.js'
import {mountLayers} from '../../presentation/layers.js'
import {boneTints} from '../../render/palette.js'
import {benchSource} from './clip-source.js'
import {jointData} from './joint-atlas.js'
import { makeComparison } from './compare-panel.js'
import { ratioForStrength } from './capacity.js'
import { makeHeat } from './heat-panel.js'
import { directEdit } from '../../presentation/direct.js'
import { barSize } from './dimensions.js'
import { categories, studies, groupFor } from './muscles.js'
import { cellRegion } from './tension.js'
import { makeAnalysis } from './analysis.js'
import { makeView } from './scene.js'
import { distance } from '../../core/frame.js'
const sides=['l','r']

export function mount({ equipment, signal, playing, $, all, active, base, motion, draw, jump, edit, pause, createView=makeView, avatarFactory, body }) {
  jointData.subscribe(draw,signal)
  $('#localGuide').hidden=!globalThis.motionLabSolvers?.bench
  const vis=Object.fromEntries(motion.display.objects.map(o=>[o.id,!!o.visible]))
  const groups=new Set([0,1,2])
  const layers=mountLayers({$,signal},$('#layers'),$('#layerPanel'),()=>{paint();draw()})
  let mode='muscles', cam='iso', study=null, previous=null
  const source=benchSource({draw,signal,playing})
  const model=motion.createModel(body,source)
  const scene=createView($('canvas'),()=>active('[data-cam]',()=>false),avatarFactory,{equipment})
  let pathKey,elbows,priorMode,startKey,startPose
  const analysis=makeAnalysis(model,vis,base,draw,jump)
  const loadsPanel=loadPanel($('#muscleCompare'))
 const inverseRead=inversePanel($('#muscleCompare'))
 const motor=motorPanel({$,motion,model,signal,pause,draw,jump})
  const heat=makeHeat({$,draw,pause,paint,analysis,jump,reader:source.read})
  const direct=directEdit({signal,$,motion,model,scene,vis,pause,draw})
  const comparison=makeComparison({$,layers,motion,base,model,scene,vis,draw,pause,jump,edit,analysis,heat,
    choose(key){
      if(mode==='bones')mode='muscles'
      heat.select(key)
    }
  })
  const planView=compensationPanel({
    host:$('#effortLab'),signal,pause,title:'卧推底部',
    modes:[['major','胸大肌受限'],['front','前三角受限'],['long','三头长头受限']],
    labels:['开肘 °','落点 cm','最高激活 %','胸大肌 N','前三角 N','三头长头 N','肘辅助 N·m','肩反力 N'],
    note:()=> '目标肌群双侧保留 60%，固定握距和力量，调整开肘与落点。按激活、肘辅助与姿态变化排序。仅检查对称底部，显示右侧。',
    describe:({pose:p})=>'开肘 '+p.r.flare+'° · 落点 '+p.touch+' cm',
    search:({p,options},...args)=>benchPlan(model,p,options,...args),
    capacity:on=>edit(p=>{p.effort={...neutral,...p.effort,fixedCapacity:on}},'effort'),
    apply:(candidate,original)=>{
      edit(p=>{
        const next=structuredClone(candidate?.pose??original.p)
        if(candidate)next.effort=candidate.settings
        delete p.effort
        Object.assign(p,next)
      },'effort')
      jump(.51)
    }
  })
  const names = categories.map((c) => c.title)
  const localBases=[...Object.keys(cellRegion),'triceps_medial','triceps_lateral']
  $('#studyTabs').innerHTML = Object.entries(studies)
    .map(([id, x]) => `<button data-study="${id}">${x.title}</button>`)
    .join('')
  for (const button of all('[data-study]'))
    button.onclick = () => {
      study = study===button.dataset.study?null:button.dataset.study
      mode='focus'
      heat.endSolo()
      if(study)heat.selectMesh(studies[study].muscles[0])
      paint()
      draw()
    }
  function paint() {
    const muscular=mode!=='bones'
    const only=heat.layers(muscular)
    vis.isolate=muscular&&!!only
    $('#obj-bar').disabled=vis.isolate
    $('#obj-bar').checked=vis.bar&&!vis.isolate
    $('#obj-bar').parentElement.title=vis.isolate?'单看肌肉时临时隐藏杠铃':''
    // Visibility and force colouring are independent. The selected muscle
    // follows the user into local view, even when its group was previously off.
    let visible=null
    if(mode==='focus'&&!only){
      const target=heat.targets()[0]
      if(study&&!studies[study].muscles.includes(target))study=null
      if(!study)groups.add(groupFor(target))
      visible=new Set(study?studies[study].muscles:localBases.filter(name=>groups.has(groupFor(name))))
    }
    names.forEach((_,i)=>{
      const box=$('#group-'+i)
      box.checked=groups.has(i)
      box.disabled=mode==='focus'&&!study&&!only&&groups.size===1&&box.checked
    })
    layers.apply(scene,{mode,groups:[...groups],study:muscular?only:null,targets:heat.targets(),solo:vis.isolate,visible})
    $('#legend').hidden=muscular
    $('#legend').innerHTML=`<span><i style="--dot:${boneTints.clavicle}"></i>锁骨</span><span><i style="--dot:${boneTints.scapula}"></i>肩胛骨</span>`
    if(cam==='girdle')$('#legend').insertAdjacentHTML('beforeend','<span id="acTravel"></span>')
    active('[data-mode]', (b) => b.dataset.mode === mode)
    active('[data-study]', (b) => mode==='focus' && b.dataset.study===study)
    $('#studyTabs').hidden = cam !== 'back' || !muscular
  }
  function sync(p,side) {
    direct.sync(p,side)
    active('[data-follow]',b=>(b.dataset.follow==='yes')===p.follow)
    const editSides=side==='both'?sides:[side]
    const off=editSides.some(s=>!model.gripAligned(p[s].palm))
    $('#wristNote').textContent=off?'当前角度超出自动搜索的握杠对齐范围，仅作演示。':'侧面看，0° 为手背与前臂对齐。'
    $('#wristNote').classList.toggle('off',off)
  }
  const cm = x => (x*100).toFixed(1)
  function dimensions(d){
    const items=[
      ['模型身高',cm(d.height)],['肩外宽',cm(d.outer)],['肩关节中心距 · 当前','<span id="shoulderSpan"></span>'],
      ['上臂 / 前臂',cm(d.upper)+' / '+cm(d.lower)],['肩至腕 · 两段合计',cm(d.arm)],
      ['杠铃全长 / 力环间距',cm(barSize.length)+' / '+cm(barSize.rings)],
      ['两挡肩内距 / 杠铃片直径',cm(barSize.collars)+' / '+cm(barSize.plate)],
      ['掌心 / 食指间距 · 当前','<span id="handSpans"></span>']
    ]
    $('#anthropometry').innerHTML=items.map(([title,value])=>'<dt>'+title+'</dt><dd>'+value+'</dd>').join('')
  }
  function render(p,t,side) {
    for (const s of sides) {
      const mark = $('#mark-' + s)
      mark.hidden = !(mode === 'bones' || cam === 'back' || side !== 'both')
      mark.classList.toggle('selected', side === s)
    }
    analysis.prepare(p)
    planView(p,{massKg:analysis.kg,...heat.settings()},p.effort?.fixedCapacity)
    if (vis.elbow && pathKey!==JSON.stringify(p)) {
      pathKey=JSON.stringify(p)
      elbows=model.elbowPath(p)
    }
    const showTravel=cam==='girdle'&&mode==='bones'
    if(showTravel){
      const key=JSON.stringify(p)
      if(startKey!==key){
        startPose=model.solve(p,0,{muscles:false})
        startKey=key
      }
    }
    const replay=motor.read(p,t,{massKg:analysis.kg,power:ratioForStrength(heat.settings().strength)})
    if(replay){
      comparison.motorMark(mode==='bones'?null:replay.motorMark)
      inverseRead(replay);scene.update(replay,{...vis,elbow:false,joint:null},elbows)
      return replay
    }
    const pose = model.solve(p,t,{inverse:true,massKg:analysis.kg,...heat.settings(),side:vis.arm,muscles:mode!=='bones'})
    inverseRead(pose);loadsPanel(pose)
    const support=pose.simulation.support
    const force=id=>support.contacts.filter(c=>c.id.startsWith(id)).reduce((n,c)=>n+c.forceN[1],0).toFixed(0)
    $('#benchSupport').textContent=support.error??('竖向支撑估算 · 背 '+force('back')+' N · 臀 '+force('pelvis')+' N · 双脚 '+force('foot')+' N。未计蹬腿，支撑分配非唯一。'+(support.barResidual.balanced?'':'杠铃力矩未闭合。'))
    if(showTravel){
      const mm=s=> (1000*Math.hypot(...pose[s].girdle.ac.map((v,i)=>v-startPose[s].girdle.ac[i]))).toFixed(1)
      $('#acTravel').textContent='锁骨外端距起点 · 左 '+mm('l')+' / 右 '+mm('r')+' mm'
    }
    if(mode==='bones')source.stop('current')
    if(!pose.simulation.recruitment.otherHeat)source.stop('opposite')
    if(mode==='bones'||$('#heatRegion').value!=='2')source.stop('minor')
    const result=mode==='bones'?null:heat.update(p,pose)
    comparison.update(p,pose,result)
    direct.frame(pose)
    scene.update(pose,vis,elbows)
    analysis.render(pose, t)
    const indexDistance=cm(pose.indexSpan)
    $('#shoulderSpan').textContent=cm(distance(pose.l.S,pose.r.S))
    $('#handSpans').textContent=cm(distance(pose.l.G,pose.r.G))+' / '+indexDistance
    $('#indexReadout').textContent='食指间距约 '+indexDistance+' cm · 力环间距 81 cm'
    return pose
  }
  $('#inspectBottom').onclick=()=>jump(motion.phases[1].target)
  for(const btn of all('[data-follow]'))btn.onclick=()=>edit(p=>{ p.follow=btn.dataset.follow==='yes' })
  for (const el of all('[data-mode]'))
    el.onclick = () => {
      priorMode=null
      mode = el.dataset.mode
      study=null
      heat.endSolo()
      paint()
      draw()
    }
  for (const [i, name] of names.entries()) {
    $('#groups').insertAdjacentHTML(
      'beforeend',
      `<label>${name}<input type="checkbox" id="group-${i}" ${groups.has(i) ? 'checked' : ''}></label>`,
    )
    $('#group-' + i).onchange = (e) => {
      if (e.target.checked) groups.add(i)
      else groups.delete(i)
      mode='focus'
      study=null
      heat.endSolo()
      if(!groups.size)groups.add(i)
      if(!groups.has(groupFor(heat.targets()[0]))){
        heat.selectMesh(Object.keys(cellRegion).find(name=>groups.has(groupFor(name))))
      }
      paint()
      draw()
    }
  }
  for (const {id:key,label} of motion.display.objects) {
    $('#objects').insertAdjacentHTML(
      'beforeend',
      `<label>${label}<input type="checkbox" id="obj-${key}" ${vis[key] ? 'checked' : ''}></label>`,
    )
    $('#obj-' + key).onchange = (e) => {
      vis[key] = e.target.checked
      draw()
    }
  }
  function chooseCamera(id) {
    if(id==='girdle'){
      if(cam!=='girdle')priorMode=mode
      mode='bones'
    }else if(priorMode){
      if(mode==='bones')mode=priorMode
      priorMode=null
    }
    if (id === 'back') {
      if (!previous) previous = { bench: vis.bench, bar: vis.bar }
      vis.bench = false
      vis.bar = previous.bar
      study = null
    } else if (previous) {
      Object.assign(vis, { bench: previous.bench, bar: previous.bar })
      study=null
      previous = null
    }
    for (const k of ['bench', 'bar']) $('#obj-' + k).checked = vis[k]
    cam = id
    scene.setView(cam)
    paint()
    draw()
    active('[data-cam]', (b) => b.dataset.cam === cam)
  }
  for (const el of all('[data-cam]'))
    el.onclick = () => chooseCamera(el.dataset.cam)
  $('#plus').onclick = () => scene.zoom(zoomStep)
  $('#minus').onclick = () => scene.zoom(1 / zoomStep)
  $('#fit').onclick = () => {
    scene.setView(cam)
    active('[data-cam]', (b) => b.dataset.cam === cam)
  }
  dimensions(model.dimensions)
  paint()
  return {
    stage:{scene,layers,paint,present(frame,p){
      if(vis.elbow&&pathKey!==JSON.stringify(p)){
        elbows=model.elbowPath(p)
        pathKey=JSON.stringify(p)
      }
      scene.update(frame,{...vis,isolate:false,joint:null,arm:vis.arm??'l'},elbows)
    }},
    renderTrial(f){scene.update(f,{...vis,elbow:false,joint:null,alignment:false,path:false},elbows)},
    sync,render,resize:scene.resize,dispose:scene.dispose,
    onSide(side){if(side!=='both')vis.arm=side},
    ready:comparison.ready,
    reset(){motor.clear();layers.reset();comparison.reset();direct.close();vis.arm='l';vis.joint=null;heat.resetStrength();heat.defaults();study=null;priorMode=null;mode='muscles';chooseCamera('iso')},
    extras(){
      const {strength,...options}=heat.settings()
      return {massKg:analysis.kg,strengthRatio:ratioForStrength(strength),...options}
    },
    restore(extra){heat.restore(extra);vis.arm='l'},
  }
}
