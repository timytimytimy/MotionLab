import {makeChart} from './chart.js'

// A curve samples a pure projection, never a second mutable display skeleton.
export function sampleSeries(metric,p,model){
  return Array.from({length:201},(_,i)=>{
    const value=metric.curve(p,i/200,model)
    return Number.isFinite(value)?value:null
  })
}
export function mountSeries({$,motion,jump,draw,base},model){
  const metrics=motion.display?.metrics?.filter(m=>m.curve)??[]
  if(!metrics.length)return
  const chart=makeChart($,jump,{
    unit:i=>metrics[i].unit??'',
    digits:i=>metrics[i].digits??1,
    seriesTitle:i=>metrics[i].label,
    trajectory:(params,i)=>sampleSeries(metrics[i],params,model),
    signatureFor:()=>null
  })
  let index=0
  if(metrics.length>1){
    const picker=document.createElement('select')
    picker.setAttribute('aria-label','曲线指标')
    for(const [i,m] of metrics.entries())picker.add(new Option(m.label,String(i)))
    picker.onchange=()=>{index=picker.selectedIndex;draw()}
    $('#foldGraph').after(picker)
  }
  $('#foldGraph').onclick=()=>{chart.expand($('#graphBody').hidden);draw()}
  return (p,t)=>{
    const at=params=>metrics[index].curve(params,t,model)
    chart.update(index,p,base,t,null,at(p),at(base))
  }
}
