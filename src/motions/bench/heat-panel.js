import {ratios,ratioForStrength,strengthForRatio} from './capacity.js'
import {comparable,targets as muscleTargets} from './comparison.js'
import {surfaceLayer} from './surface.js'
import {regions,cellRegion,maxima,maxExtension,sample,bundleNames} from './tension.js'

import {heatTint} from '../../render/palette.js'
export {heatTint}
export function colorsFor(result){
  const colors={}
  if(!result.ratios)return colors
  for(const [base,id] of Object.entries(cellRegion))
    colors[base]=heatTint(Math.sqrt(result.ratios[id]))
  // There are no independent medial/lateral bundle forces in this model.
  // Display the shared residual EXTENSION torque, never the flexion magnitude.
  const tint=heatTint(Math.sqrt(result.extensionNm/maxExtension))
  colors.triceps_medial=colors.triceps_lateral=tint
  return colors
}
export function minorDifference(p,pose,kg,level,shift,result,reader=sample){
  if(result.error)return null
  const fixed={...p,l:{...p.l,retract:10,travel:0},r:{...p.r,retract:10,travel:0}}
  const ref=reader(fixed,{...pose,r:{...pose.r,retract:10}},kg,level,shift,result.strength,'minor',result.selectedSide)
  return !comparable(result,ref)?null:result.sums[2]-ref.sums[2]
}
const triMeshes=['triceps_long','triceps_medial','triceps_lateral']
const limits=['关闭','放宽','默认','收紧']
export function makeHeat({$,draw,pause,paint,analysis,jump,reader}){
  const region=$('#heatRegion'),levels=$('#stability'),shift=$('#heatShift'),info=$('#heatInfo')
  const power=$('#strength'),extra=$('#detailStrength')
  for(const el of [power,extra]){
    for(const ratio of ratios)el.add(new Option(ratio+'× · 参考 '+Math.round(ratio*100)+' kg',String(ratio)))
    el.onchange=()=>{setPower(Number(el.value));draw()}
  }
  function setPower(n){power.value=extra.value=String(n)}
  setPower(1)
  let solo=false,latest=null
  const targets=()=>region.value==='group'?triMeshes:muscleTargets(region.value)
  const alpha=$('#surfaceAlpha'),auto=$('#surfaceAuto')
  let manual=null, surface=null
  alpha.oninput=()=>{manual=alpha.valueAsNumber/100;paint();draw()}
  auto.onclick=()=>{manual=null;paint();draw()}
  function syncSurface(enabled){
    surface=enabled&&!solo?surfaceLayer(targets(),manual):null
    $('#surfaceOptions').hidden=!surface
    if(!surface)return
    const value=Math.round(surface.opacity*100)
    alpha.value=value
    alpha.style.setProperty('--v',value+'%')
    $('#surfaceValue').textContent=value+'%'
    auto.setAttribute('aria-pressed',String(manual===null))
    $('#surfaceNote').textContent=manual!==null?'手动调节，所选肌肉保持清晰':
      '选择深层肌肉时自动淡化遮挡部位'
  }
  const rows=regions.map(([label,ids],i)=>{
    region.add(new Option(label,String(i)))
    const row=document.createElement('div')
    row.className='heatRow'
    row.innerHTML='<div class="row"><button>'+label+'</button><div class="grow"></div><output></output></div>'+
      '<details><summary>'+ids.length+' 束 · 区域峰值 '+maxima[i].toFixed(1)+' N</summary>'+
      ids.map(j=>'<div class="row">'+bundleNames[j]+'<div class="grow"></div><output></output></div>').join('')+'</details>'
    row.querySelector('button').onclick=()=>{
      region.value=String(i)
      info.close()
      paint()
      draw()
    }
    $('#heatRows').append(row)
    return [...row.querySelectorAll('output')]
  })
  region.add(new Option('胸大肌','major'))
  region.add(new Option('三头肌 · 伸肘辅助','group'))
  const nm=v=>v==null?'—':v.toFixed(1)+' N·m'
  const fmt=n=>n==null?'—':n.toFixed(2)+' N'
  function details(){
    const {result,kg,t}=latest
    $('#heatCaption').textContent=kg+' kg · 周期 '+(t*100).toFixed(1)+'% · '+$('#heatSource').textContent
    const peak=$('#peakActivation')
    peak.hidden=!result.peaks
    if(result.peaks){
      const values=result.peaks.map(n=>(n*100).toFixed(1))
      peak.textContent=(result.interpolated?'相邻采样点的最高肌束激活 ':'当前最高肌束激活 ')+[...new Set(values)].join('–')+'% · 模型估算'
    }
    $('#elbowCaption').textContent='伸肘辅助力矩 '+nm(result.extensionNm)+' · 三头肌内外侧共用此示意，长头单独计算。'
    rows.forEach(([sum,...bundles],i)=>{
      sum.textContent=fmt(result.sums?.[i])
      bundles.forEach((out,j)=>out.textContent=fmt(result.values?.[regions[i][1][j]]))
    })
  }
  $('#heatOnly').onclick=()=>{solo=!solo;paint();draw()}
  region.onchange=()=>{
    paint();draw()
  }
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
    manual=null
  }
  function demo(key){
    info.close()
    defaults()
    region.value='2'
    pause()
    $('#preset').value=key
    $('#preset').dispatchEvent(new Event('change'))
    paint()
    jump(.82)
  }
  $('#demoTen').onclick=()=>demo('still')
  $('#demoZero').onclick=()=>demo('neutralScapula')
  return {
    select(key){
      region.value=key
      paint()
    },
    defaults,surface:()=>surface,targets,
    endSolo(){solo=false},
    selectMesh(base){region.value=String(cellRegion[base])},
    resetStrength(){setPower(1)},
    settings(){return {strength:strengthForRatio(+power.value),heatLevel:+levels.value,heatShift:+shift.value}},
    restore({heatLevel=2,heatShift=-5,strength}){
      setPower(ratioForStrength(strength))
      levels.value=String(heatLevel)
      shift.value=String(heatShift)
    },
    layers(enabled){
      $('#heatPanel').hidden=!enabled
      $('#heatOnly').textContent=solo?'返回':'单看'
      $('#heatOnly').setAttribute('aria-pressed',String(solo))
      syncSurface(enabled)
      $('#triLegend').hidden=solo
      return solo?targets():null
    },
    update(p,pose){
      const kg=analysis.kg
      const result=pose.simulation.recruitment
      latest={result,kg,t:pose.t}
      const i=+region.value
      const triceps=region.value==='group'
      $('#heatForce').textContent=triceps?nm(result.extensionNm):fmt(region.value==='major'&&result.sums?result.sums[0]+result.sums[1]:result.sums?.[i])
      const detail=$('#focusRead'), note=$('#heatDelta')
      detail.hidden=(!triceps&&i!==2)||!!result.error
      if(!detail.hidden){
        let ratio
        if(triceps){
          note.textContent='长头 '+fmt(result.sums[6])+' · 内外侧为伸肘辅助示意'
          ratio=result.ratios[6]
        }else{
          const delta=minorDifference(p,pose,kg,+levels.value,+shift.value,result,reader)
          note.textContent=delta==null?'后缩 10° 暂无可比结果':
            '较同帧后缩 10°  '+(Math.abs(delta)<.005?'持平':(delta>0?'↑ +':'↓ −')+fmt(Math.abs(delta)))
          ratio=result.ratios[2]
        }
        $('#heatTrack i').style.width=(Math.sqrt(ratio)*100)+'%'
      }
      const source=$('#heatSource')
      source.classList.toggle('empty',!!result.error)
      const method=result.mirrored?'同深度估算':result.interpolated?'插值':'采样'
      const origin=result.unverified?'跨姿态估算':result.source==='opensim-wasm'?(result.interpolated?'本机插值':'本机直解')+
        (result.refining?' · 补算中':''):result.preparing?'预计算 · 本机加载中':result.source==='opensim-clip'?'预计算曲线':'原采样表 · '+method
      const adjustment=Math.abs(result.lowerMm)>=.05?
        ' · 杠高'+(result.lowerMm>0?'降低':'抬高')+Math.abs(result.lowerMm).toFixed(1)+' mm':''
      source.textContent=result.error?(result.pending||result.failed?'':'无张力数据 · ')+result.error:
        'OpenSim · '+origin+adjustment
      source.title=result.error||[result.source==='opensim-wasm'?'WebAssembly · 最近一次求解 '+result.solveMs+' ms · '+result.samples+' 个曲线采样点':'',limits[+levels.value]+'约束',(+shift.value)+'° 偏移',
        result.mirrored?'下放按同深度估算':'',adjustment?'适配求解骨架臂长，仅影响张力模型':''].filter(Boolean).join(' · ')
      source.textContent+=' · 力量 '+power.value+'×'
      $('#heatScale').hidden=!!result.error||!detail.hidden
      pose.tensionColors=colorsFor(result)
      if(result.otherHeat){
        const side=result.selectedSide
        pose.tensionColorsBySide={[side]:pose.tensionColors,[side==='l'?'r':'l']:colorsFor(result.otherHeat)}
        source.textContent+=' · '+(side==='l'?'左侧':'右侧')
      }
      if(info.open)details()
      return result
    }
  }
}
