import {presetsFor,cached} from './trajectory-cache.js'
import {cases,parameters,loadKg} from './scenarios.js'

// Preview only exact preset poses. A personalized trial always takes priority,
// even if its solver level did not include muscle recruitment.
export function proTension(m,table,trial,draw,signal,stage){
 const slot=document.createElement('div')
 slot.className='proTension'
 document.querySelector('#trialResult').before(slot)
 const presets=cases(m.id)
 const poses=new Map(presets.map(s=>[JSON.stringify(parameters(m,s)),s]))
 const prompt=document.createElement('button')
 prompt.textContent='按当前参数计算张力'
 prompt.className='tensionRun'
 prompt.onclick=()=>trial.solveMuscles()
 const label=document.createElement('label')
 label.className='tensionRef'
 const select=document.createElement('select')
 select.setAttribute('aria-label','更换参考动作')
 for(const s of presets)select.add(new Option(s.name,s.id))
 label.append('参考动作',select)
 let ref,loaded=false
 select.onchange=()=>{ref=presets.find(s=>s.id===select.value);draw()}
 function enter(reference){
  ref=presets.find(s=>s.id===reference)??presets[0]
  select.value=ref.id
  table.attach(slot,meshes=>{
   stage.layers.preview(meshes.length?meshes:null)
   stage.paint()
  },trial.side)
  table.tools.append(label,prompt)
  trial.side(table.side)
  if(!cached(m.id)&&!loaded){
   loaded=true
   presetsFor(m.id).then(data=>{if(data&&!signal?.aborted)draw()})
  }
 }
 function render(p,f,t){
  const data=cached(m.id)
  const match=!f&&poses.get(JSON.stringify(p))
  const current=f?trial.series():data?.[match?.id]
  const baseline=data?.[ref.id]
  const motor=f?.simulation.motor
  const side=table.side?'r':'l'
  slot.hidden=!!f&&!current
  if(slot.hidden){table.hide();return}
  prompt.hidden=!!current
  const standard='参考体型 · '+loadKg(m.id)+' kg'
  const source=f?'个体回放 · '+trial.load()+' kg':match?match.name+' · '+standard+' 预览':'已修改姿态，请计算当前张力'
  const note=source+'。'+(baseline?'参考动作使用'+standard+'。':'未载入参考数据。')+'点肌群查看全程曲线。'
  if(table.context.textContent!==note)table.context.textContent=note
  const active=motor?[...(motor[side]?.names??[]),...(motor.spine?.names??[])]:null
  table.render(current,baseline,f?.t??t,active)
 }
 return {enter,render,leave(){label.remove();prompt.remove();return ref?.id}}
}
