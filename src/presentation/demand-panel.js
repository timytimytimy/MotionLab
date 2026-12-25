import {demandTrace,compareTraces} from '../simulation/demand.js'
const fmt=v=>v.toFixed(1)
const labels={hip:'髋屈伸',knee:'膝屈伸',ankle:'踝屈伸',shoulder:'肩合矩',elbow:'肘屈伸',wrist:'腕合矩'}
const name=id=>id==='L5'?'腰骶屈伸':(id[0]==='l'?'左':'右')+labels[id.slice(2)]
let reference
export function demandPanel(){
 const node=document.createElement('details')
 node.className='demand'
 node.innerHTML='<summary>全程负荷对比</summary><div><button data-pin>设当前为基准</button> <button data-clear>清除基准</button></div>'+
  '<label>关节中心偏移测试 <input type="number" step="any" min="0" value="10" aria-label="关节中心偏移毫米"> mm</label><section></section>'
 const out=node.querySelector('section'),radius=node.querySelector('input')
 const pin=node.querySelector('[data-pin]'),clear=node.querySelector('[data-clear]')
 let current
 function render(){
  const a=reference,b=current
  pin.disabled=b.incomplete
  clear.disabled=!a
  try{
   const rows=compareTraces(a,b,radius.valueAsNumber)
   const mode=a&&a.run!==b.run
   const head=mode?'基准 '+a.run+' · '+a.seconds.toFixed(2)+' s → 当前 '+b.seconds.toFixed(2)+' s':
    a?'已设为基准。退出回放，调整参数并重新计算。':'设为基准后退出回放，调整一个参数再算。'
   out.innerHTML='<p>'+head+'</p><table><tr><th>峰值 N·m</th>'+(mode?'<th>基准</th>':'')+'<th>当前</th><th>峰值帧</th><th>'+(mode?'变化':'偏移范围')+'</th></tr>'+
    rows.map(({id,before,after,change,direction})=>{
     const mark=direction==='down'?'↓':direction==='up'?'↑':'待定'
     return '<tr><td>'+name(id)+'</td>'+(mode?'<td>'+fmt(before.value)+'</td>':'')+'<td>'+fmt(after.value)+'</td><td>'+(after.index+1)+'</td><td>'+
      (mode?mark+' '+(change>0?'+':'')+fmt(change):fmt(after.lower)+'–'+fmt(after.upper))+'</td></tr>'
    }).join('')+'</table><p>箭头表示两次峰值范围不重叠。固定力和轴，只移动力矩参考点，默认 10 mm 为敏感性测试。未计入视频姿态、速度或接触误差。峰值取绝对值，变化包含节奏差异。</p>'+
    '<p>比较净力矩，不推断肌力或损伤。当前部分解 '+b.partial+' 帧'+(mode?'，基准 '+a.partial+' 帧':'')+'。'+(b.extended?'其中有髋屈超过 120° 的样本，肌肉几何为外推。':'')+'</p>'
  }catch(e){out.textContent=e.message}
 }
 pin.onclick=()=>{reference=current;render()}
 clear.onclick=()=>{reference=undefined;render()}
 radius.oninput=render
 return {node,bind(m,t,frames){
  current=demandTrace(m,t,frames)
  node.querySelector('summary').textContent='全程负荷对比'+(reference?' · 已有基准':' · 可设基准')
  node.open=!!reference
  render()
  return Object.entries(current.reports).map(([k,r])=>(k==='hip'?'伸髋':k==='knee'?'伸膝':'背伸')+'折算参考值 '+fmt(r.value)+' N·m，拟合 RMSE '+fmt(r.rmse)+' N·m'+(r.heldOutRmse!=null?'，留一角度 RMSE '+fmt(r.heldOutRmse)+' N·m':'')+(r.orderConflicts?'，角度趋势冲突 '+r.orderConflicts+' 对':'')).join(' · ')
 }}
}

export function sectionReport(spine,regions){
 if(!spine?.transfer)return ''
 const v=spine.transfer
 const text=v=>v==null?'待核':v?'可解':'无解'
 const diagnosis=regions?'<p>固定腹压 · 腰段'+text(regions.lumbar)+'，胸段'+text(regions.thorax)+'，仅 L5/S1 与 L4/L5 '+text(regions.caudal)+'</p>':''
 return diagnosis+'<details class="sectionLoad"><summary>腰骶力矩分解 · '+fmt(spine.discs[0].moment)+' N·m</summary>'+
  '<p>杠铃重心到腰骶水平距离（带方向） '+fmt(100*v.arm)+' cm。外屈为正。</p>'+
  '<p>杠铃重力 '+fmt(v.weight)+'，杠铃惯性 '+fmt(v.inertia)+'，杠片支撑 '+fmt(v.support)+'，上体与其他支撑 '+fmt(v.trunk)+' N·m。</p>'+
  '<table><tr><th>相邻截面</th><th>合力平移</th><th>局部余项</th><th>力矩差</th></tr>'+
  v.changes.map(({transport,local,difference},i)=>'<tr><td>'+spine.discs[i].name+'</td><td>'+fmt(transport)+'</td><td>'+fmt(local)+'</td><td>'+fmt(difference)+'</td></tr>').join('')+
  '</table><p>各行是本截面减去上一解剖层的外力矩，单位 N·m。局部余项包含载荷分配和插值。</p></details>'
}
