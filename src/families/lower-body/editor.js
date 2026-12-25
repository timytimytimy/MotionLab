import {motorPanel} from '../../presentation/motor-panel.js'
import {inversePanel} from '../../presentation/inverse-panel.js'
import {loadPanel} from '../../presentation/load-path.js'
import {directEdit} from '../../presentation/direct.js'
import {zoomStep} from '../../render/view.js'
import {standardView} from '../../render/view.js'
import {makeChart} from '../../presentation/chart.js'
import {musclePanel} from './panel.js'
import {Vector3} from 'three'

export function mount(ctx){
 const {$,all,motion,body,avatarFactory,equipment,base,active,draw,jump,createView=standardView}=ctx
 $('#strategyNote').textContent=motion.display.strategyNote
 const model=motion.createModel(body),d=motion.display,metrics=d.metrics
 const loadsPanel=loadPanel($('#muscleCompare'))
 const inverseRead=inversePanel($('#muscleCompare'))
 const motor=motorPanel({...ctx,model})
 model.local?.connect(draw)
 const view=createView($('canvas'),()=>{cam=null;active('[data-cam]',()=>false)},avatarFactory,{display:d,equipment})
 const vis={line:true,bar:true}
 const direct=directEdit({...ctx,model,scene:view,vis})
 let mode='muscles',cam='iso',side='l',metric=metrics[0]
 const panel=musclePanel(ctx,model,select,()=>side,s=>{side=s},()=>mode,m=>{mode=m},paint,()=>metric,view)
 metric=panel.metrics[0]
 function select(m){
  metric=m
  if(m.index!==undefined)panel.choose(m.index)
  else {panel.unSolo();paint()}
  chart.expand(true);draw()
 }
 const switchView=id=>{
  cam=id;view.setView(id);active('[data-cam]',b=>b.dataset.cam===id)
 }
 for(const btn of all('[data-cam]'))btn.onclick=()=>switchView(btn.dataset.cam)
 $('#plus').onclick=()=>view.zoom(zoomStep)
 $('#minus').onclick=()=>view.zoom(1/zoomStep)
 $('#fit').onclick=()=>switchView(cam??'iso')
 function paint(){
  panel.layers(view,mode)
  active('[data-mode]',b=>b.dataset.mode===mode)
  for(const [id,k] of [['#plumb','line'],['#gear','bar']]){
   const btn=$(id)
   btn.checked=vis[k]
   btn.onchange=()=>{vis[k]=btn.checked;paint();draw()}
  }
 }
 for(const b of all('[data-mode]'))b.onclick=()=>{mode=b.dataset.mode;panel.unSolo();paint();draw()}
 paint()
 let trial
 const chart=makeChart($,jump,{
   zoom:()=>!!trial,unit:()=>metric.unit.trim(),digits:()=>1,seriesTitle:()=>trial?'代偿曲线':'动作曲线',
   signatureFor:opts=>[side,opts,model.local?.revision,trial?.version],
   trajectory:(p,k,opts)=>trial?trial.rows.map(row=>{
    const f=p===opts.ref?trial.initial:row
    return metric.index===undefined?metric.read(f,side):f.result.sums[metric.index]
   }):metric.index!==undefined?
    panel.trajectory(p,side,p===opts?.ref?opts.before:opts.now,metric.index):Array.from({length:201},(_,i)=>metric.curve(p,i/200,model,side,p===opts?.ref?opts.before:opts.now))
 })
 const picker=document.createElement('select')
 picker.setAttribute('aria-label','曲线指标')
 const available=[...panel.metrics,...(d.discMetrics??[]),...metrics]
 available.forEach(m=>picker.add(new Option(m.label,m.id)))
 const choice=document.createElement('select')
 choice.setAttribute('aria-label','曲线侧别')
 choice.add(new Option('左侧','l'));choice.add(new Option('右侧','r'))
 $('#foldGraph').after(picker,choice)
 picker.onchange=()=>select(available[picker.selectedIndex])
 choice.onchange=()=>{side=choice.value;draw()}
 $('#foldGraph').onclick=()=>{chart.expand($('#graphBody').hidden);draw()}
 const rows=[]
 for(const m of metrics){
  if(m.id==='left')continue
  const tr=document.createElement('tr')
  const single=m.single||['height','pitch','barZ','systemZ'].includes(m.id)
  const moment=m.unit.includes('N')
  tr.insertCell().textContent=m.label
  for(const s of single?['l']:['l','r']){
   const cell=tr.insertCell()
   if(single)cell.colSpan=2
   const b=document.createElement('button')
   b.setAttribute('aria-label',(single?'':s==='l'?'左侧':'右侧')+m.label+'曲线')
   cell.append(b)
   b.onclick=()=>{if(!single)side=s;select(m);if(!panel.open)$('#showPanel').click()}
   rows.push(frame=>{
    b.textContent=m.read(frame,s).toFixed(1)+(moment?'':m.unit)
    b.classList.toggle('active',metric===m&&(single||side===s))
   })
  }
  $(moment?'#liveMoments':'#angles').append(tr)
 }
 function show(frame,p,t){
  const f=frame.metrics.left
  $('#shareL').textContent=f.toFixed(1)+'%'
  $('#shareR').textContent=(100-f).toFixed(1)+'%'
  $('.footBar i').style.width=f+'%'
  for(const row of rows)row(frame)
  picker.value=metric.id;choice.value=side
  choice.hidden=!!metric.disc||!!metric.single||['height','pitch','left','barZ','systemZ'].includes(metric.id)
  const {a,b,baselineData,baseMetrics}=panel.update(frame,p,t,trial)
  const i=metric.index
  if(!panel.open)return
  const ref={...baselineData.p}
  chart.update(metric.id,p,ref,t,{ref,now:panel.options(),before:baselineData.options},
    i===undefined?metric.read(frame,side):a.sums?.[i]??null,
    i===undefined?metric.read(baseMetrics,side):b.sums?.[i]??null)
 }
 const layer=$('#sqAnalysis')
 const labels=['hip','knee','ankle']
 const selectedKey=()=>({kneeAngle:'knee',hipAngle:'hip',shinAngle:'ankle'})[metric.id]??metric.id
 view.onProjection((frame,project,w,h)=>{
   if(frame.personal||frame.preview){layer.hidden=true;return}
   layer.hidden=!!frame.simulation.motor||!panel.open||cam!=='side'||!vis.line
   panel.projectLabel(view,frame,project,w,h,!panel.open||!layer.hidden||(!frame.simulation.motor&&metric.index===undefined))
   if(layer.hidden)return
   const c=frame.support[side],m=frame.metrics[side]
   const at=a=>project(new Vector3(...a))
   const path=points=>points.map(({x,y},i)=>(i?'L':'M')+x+' '+y).join(' ')
   const pts=labels.map(k=>at(c.points[k]))
   const bar=at(frame.equipment.bar.position)
   const spine=frame.bending?[5,4,3,2,1].map(i=>at(frame.joints['spine_0'+i].world)):[]
   const chain=frame.shoulders?[bar,at(frame.shoulders[side]),...spine,...pts]:[bar,...pts]
   $('#legAxis').setAttribute('d',path(chain))
   const joint=selectedKey(),ix=labels.indexOf(joint)
   const lines=[]
   labels.forEach((k,i)=>{
     const {x,y}=pts[i],sel=k===joint
     const tag=$('#sq-'+k)
     const dir=i===1?-1:1
     const px=Math.min(w-108,Math.max(4,x+(dir===1?52:-154)))
     const py=Math.min(h-58,Math.max(42,y-(i===2?42:16)))
     tag.style.transform='translate('+px+'px,'+py+'px)'
     tag.classList.toggle('chosen',sel)
     tag.textContent=['髋','膝','踝'][i]+' '+m[k].toFixed(1)+' N·m'
     lines.push(path([pts[i],{x:px+(dir===1?0:100),y:py+14}]))
     const dot=$('#sq-dot-'+k)
     dot.setAttribute('cx',x);dot.setAttribute('cy',y)
     dot.setAttribute('fill',sel?'var(--warm)':'var(--guide-tip)')
   })
   $('#legLabels').setAttribute('d',lines.join(' '))
   $('#legLever').setAttribute('d',ix<0?'':path([pts[ix],{x:at(c.contacts[0].point).x,y:pts[ix].y}]))
 })
 for(const id of labels)$('#sq-'+id).onclick=()=>select(metrics.find(m=>m.id===id))
 return {
  stage:{scene:view,layers:panel.anatomy,paint,present:frame=>view.update(frame,vis)},
  keyTime:(t,dir)=>panel.replay?.keyTime(t,dir),
  sync:direct.sync,ready:panel.ready,resize:view.resize,dispose(){model.local?.dispose();view.dispose()},
  extras:panel.extras,restore:panel.restore,
  reset(){motor.clear();direct.close();panel.reset();mode='muscles';vis.bar=vis.line=true;metric=panel.metrics[0];side='l';paint();switchView('iso')},
  renderTrial(f){view.update(f,vis)},
  render(p,t){
    const opts=panel.options()
    const replay=motor.read(p,t,{...opts,coreVisible:opts.curve!=null})
    if(replay){
     inverseRead(replay);view.update(replay,vis)
     return replay
    }
    trial=panel.replay?.update(p,t,panel.open)
    if(trial)t=trial.index/200
    const frame=model.solve(p,t,trial?{dynamic:trial.current,curve:panel.options().curve}:{...panel.options(),inverse:true})
    if(trial){
     frame.simulation.method=trial.current.method??'planar-forward-inverse'
     frame.simulation.report.scope=trial.current.method?'dynamic-contact':'dynamic-fixed-feet'
     frame.replayTime=t
    }
    inverseRead(frame);loadsPanel(frame);direct.frame(frame);show(frame,p,t);view.update(frame,vis)
    return frame
  }
 }
}
