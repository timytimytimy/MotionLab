import {regions,cellRegion,maxima,sample,bundleNames} from './tension.js'

// Palette from light apricot to saturated red. The fixed scale never
// renormalizes with time, pose selection, or constraint switches.
const stops=[[246,222,186],[255,157,76],[251,70,45],[218,21,49],[149,0,32]]
export function heatTint(ratio){
  const x=Math.min(1,Math.max(0,ratio))*4
  const i=Math.min(3,Math.floor(x))
  return stops[i].reduce((color,v,j)=>color*256+Math.round(v+(x-i)*(stops[i+1][j]-v)),0)
}
const limits=['关闭','放宽','默认','收紧']
export function makeHeat({$,draw,pause,paint,analysis,jump}){
  const region=$('#heatRegion'),levels=$('#stability'),shift=$('#heatShift'),info=$('#heatInfo')
  let solo=false,latest=null
  const rows=regions.map(([label,ids],i)=>{
    region.add(new Option(label,String(i)))
    const row=document.createElement('div')
    row.className='heatRow'
    row.innerHTML='<div class="row"><button>'+label+'</button><div class="grow"></div><output></output></div>'+
      '<details><summary>'+ids.length+' 束 · 区域峰值 '+maxima[i].toFixed(1)+' N</summary>'+
      ids.map(j=>'<div class="row">'+bundleNames[j]+'<div class="grow"></div><output></output></div>').join('')+'</details>'
    row.querySelector('button').onclick=()=>{
      region.value=String(i)
      solo=true
      info.close()
      paint()
      draw()
    }
    $('#heatRows').append(row)
    return [...row.querySelectorAll('output')]
  })
  const fmt=n=>n==null?'—':n.toFixed(2)+' N'
  function details(){
    const {result,kg,t}=latest
    $('#heatCaption').textContent=kg+' kg · 周期 '+(t*100).toFixed(1)+'% · '+(result.error||$('#heatSource').textContent)
    rows.forEach(([sum,...bundles],i)=>{
      sum.textContent=fmt(result.sums?.[i])
      bundles.forEach((out,j)=>out.textContent=fmt(result.values?.[regions[i][1][j]]))
    })
  }
  $('#heatOnly').onclick=()=>{solo=!solo;paint();draw()}
  region.onchange=()=>{paint();draw()}
  $('#heatDetails').onclick=()=>{
    pause()
    details()
    info.showModal()
  }
  $('#heatClose').onclick=()=>info.close()
  levels.onchange=shift.onchange=()=>draw()
  function defaults(){
    levels.value='2'
    shift.value='-5'
    region.value='0'
    solo=false
  }
  function demo(key){
    info.close()
    defaults()
    region.value='2'
    solo=true
    analysis.kg=40
    pause()
    $('#preset').value=key
    $('#preset').dispatchEvent(new Event('change'))
    paint()
    jump(.82)
  }
  $('#demoTen').onclick=()=>demo('still')
  $('#demoZero').onclick=()=>demo('neutralScapula')
  return {
    defaults,
    settings(){return {heatLevel:+levels.value,heatShift:+shift.value}},
    restore({heatLevel=2,heatShift=-5}){
      levels.value=String(heatLevel)
      shift.value=String(heatShift)
    },
    layers(enabled){
      $('#heatPanel').hidden=!enabled
      $('#heatOnly').textContent=solo?'全身':'单看'
      $('#heatOnly').setAttribute('aria-pressed',String(solo))
      return solo?regions[+region.value][2]:null
    },
    update(p,pose){
      const kg=analysis.kg
      const result=pose.bodyId==='human-muscle-rig@1.0.0'
        ? sample(p,pose,kg,+levels.value,+shift.value)
        : {error:'此人体未采样'}
      latest={result,kg,t:pose.t}
      const i=+region.value
      $('#heatForce').textContent=fmt(result.sums?.[i])
      const source=$('#heatSource')
      source.classList.toggle('empty',!!result.error)
      const method=result.mirrored?'同深度估算':result.interpolated?'插值':'采样'
      source.textContent=result.error?'无张力数据 · '+result.error:
        'OpenSim '+method+' · '+limits[+levels.value]+'约束 · '+(+shift.value)+'° 偏移'
      $('#heatScale').hidden=!!result.error
      pose.tensionColors={}
      if(result.ratios){
        for(const [base,id] of Object.entries(cellRegion)){
          pose.tensionColors[base]=heatTint(result.ratios[id])
        }
      }
      if(info.open)details()
    }
  }
}
