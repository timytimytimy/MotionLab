import {groups,neutral,changed,readEffort,handLoad} from './effort.js'

export function effortPanel($,edit,vis,draw){
  const fields=Object.keys(neutral)
  const controls=Object.fromEntries(fields.map(k=>[k,$('#effort-'+k)]))
  for(const [key,[name]] of Object.entries(groups))controls.muscle.add(new Option(name,key))
  for(const [k,el] of Object.entries(controls)){
    el.oninput=()=>edit(p=>{
      p.effort=readEffort({...p.effort,[k]:el.type==='range'?el.valueAsNumber:el.value})
      // Explicit physical mass offset in metres. Never infer it from measured hand forces.
      if(key==='left')p.offsetM=(p.effort.left-50)*p.grip/10000
    },'effort')
  }
  $('#clearEffort').onclick=()=>edit(p=>{delete p.effort;delete p.offsetM},'effort')
  const view=$('#effortView')
  view.onchange=()=>{vis.arm=view.value;draw()}
  return function sync(p,kg){
    const e=p.effort??neutral
    view.value=vis.arm
    for(const k of fields){
      const el=controls[k]
      if(el.value!==String(e[k]))el.value=e[k]
      if(el.type==='range')el.style.setProperty('--v',(e[k]-el.min)*100/(el.max-el.min)+'%')
    }
    const {spread,left,capacity}=e
    const direction=spread===0?'垂直':(spread>0?'外掰 ':'内夹 ')+Math.abs(spread)+'%'
    const split='左 '+left+'% · 右 '+(100-left)+'%'
    const limit=(e.side==='both'?'':e.side==='l'?'左':'右')+groups[e.muscle][0]+' '+capacity+'%'
    $('#effortDirection').textContent=direction
    $('#effortShare').textContent=split
    $('#effortLimit').textContent=capacity+'%'
    $('#effortSummary').textContent=changed(e)?[e.fixedCapacity?'固定力量':'',spread?direction:'',left!==50?'左 '+left+'%':'',capacity!==100?limit:''].filter(Boolean).join(' · '):'均分 · 垂直 · 无限制'
    const [x,y]=handLoad(p,kg,vis.arm)
    const offset=Math.abs(p.offsetM??0)*100
    $('#effortNote').textContent='竖直 '+(-y).toFixed(1)+' N · 横向 '+Math.abs(x).toFixed(1)+' N'+
      (offset?' · 重心偏'+(left>50?'左':'右')+offset.toFixed(1)+' cm':'')
  }
}
