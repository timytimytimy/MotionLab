const label={bflh:'股二头肌长头',semiten:'半腱肌',semimem:'半膜肌'}
const fmt=(x,d=1)=>Number.isFinite(x)?(Math.abs(x)<.5*10**(-d)?0:x).toFixed(d):'—'

export function posteriorSummary(p,discs){
 if(!p)return ''
 const span=p.outsideLengthSpan?'超出超声研究的髋膝角度范围。':'超声仅覆盖 6 个组合姿势，未验证当前个体。'
 const passive=p.outsidePassiveSpan?'超出被动牵伸实验角度范围。':'被动牵伸实验与动态负重条件不同。'
 const a=discs[0]?.stress?.centre?.pressureMM,b=discs[1]?.stress?.centre?.pressureMM
 const opposing=Number.isFinite(a)&&Number.isFinite(b)&&a*b<0&&Math.min(Math.abs(a),Math.abs(b))>=.005
 return '<p><b>后侧链核验</b> · 三束腘绳肌贡献伸髋力矩，主动 '+fmt(p.activeNm)+'、被动 '+fmt(p.passiveNm)+' N·m。</p>'+
  '<p>与研究对照，路径伸长偏大，半腱肌受拉起点偏晚，部分姿势的被动力矩偏高。'+span+passive+'</p>'+
  (opposing?'<p>L5/S1 与 L4/L5 压力中心偏移方向相反。来自模型平衡分配，未实测节段位移。</p>':'')
}

export function posteriorTable(p){
 if(!p)return ''
 return '<p><b>腘绳肌与伸髋力矩</b> · 髋屈 '+fmt(p.hip)+'°，膝屈 '+fmt(p.knee)+'°。正值伸髋，负值屈髋。</p>'+
  '<table><tr><th>跨髋肌束</th><th>全长 / 力臂 mm</th><th>主动 / 被动 N</th></tr>'+
  p.rows.map(v=>'<tr><td>'+label[v.id]+(v.wrapped?' *':'')+'</td><td>'+fmt(v.lengthMM)+' / '+fmt(v.armMM)+'</td><td>'+fmt(v.activeN,0)+' / '+fmt(v.passiveN,0)+'</td></tr>').join('')+
  '</table><p>* 近端绕行。全长含肌腱。三束合计 '+fmt(p.activeNm+p.passiveNm)+'，其他肌束净贡献 '+fmt(p.otherNm)+'，残差 '+fmt(p.residualNm,3)+'，伸髋净需求 '+fmt(p.netNm)+' N·m。</p>'
}

export function pressureTable(discs){
 if(!discs.some(d=>d.stress?.centre))return ''
 const levels=discs.slice(0,2).map(d=>d.name+' '+fmt(d.stress?.nucleus,2)).join('，')
 return '<p><b>髓核压力估算</b> · '+levels+' MPa。20 kg 提举对照中模型读数偏高，未验证个人绝对压力。</p>'+
  '<p><b>椎间压力中心</b> · 正值向前，负值向后。压力中心仅计受压区域，合力位置同时计入受拉区域。附加力矩由平衡反推，未实测。限值仅适用于全受压假设。</p>'+
  '<table><tr><th>节段</th><th>附加 N·m</th><th>压力中心 / 合力 mm</th><th>限值 mm</th></tr>'+
  discs.map(d=>{
   const c=d.stress?.centre
   return '<tr><td>'+d.name+(c?.mixed?' *':'')+'</td><td>'+fmt(d.bearingNm,2)+'</td><td>'+fmt(c?.pressureMM,2)+' / '+fmt(c?.netMM,2)+'</td><td>'+fmt(1000*d.coreM,2)+'</td></tr>'
  }).join('')+'</table>'+
  (discs.some(d=>d.stress?.centre?.mixed)?'<p>* 截面同时受拉和受压。</p>':'')
}
