const quantities=[['compression','压缩'],['shear','剪切'],['tension','被动张力'],['moment','净力矩']]
export const discMetrics=['L5/S1','L4/L5','T12/L1','T8/T9'].flatMap((name,i)=>
 quantities.map(([key,label])=>({
  id:'disc-'+i+'-'+key,disc:true,label:name+' '+label,unit:key==='moment'?' N·m':' N',
  read:frame=>frame.discs[i][key],
  curve:(p,t,model,side,opts)=>model.discsAt(p,t,opts)[i][key]
 })))

export function discPanel({$,pause,jump,motion},select){
 const box=document.createElement('section')
 box.style.cssText='padding:10px 0;border-bottom:1px solid var(--divider);font-size:12px;line-height:1.6;font-variant-numeric:tabular-nums'
 box.innerHTML=`<div class="row"><strong>弯腰硬拉</strong><span class="grow"></span><button>回到离地</button></div>
 <div class="angles"></div>
 <div class="now"></div>
 <table style="width:100%;font-size:inherit;table-layout:fixed">
 <thead><tr><th>节段</th><th>压缩</th><th>剪切</th><th>被动张力</th><th>净力矩</th></tr></thead><tbody></tbody></table>
 <div class="note" style="color:var(--warm-light)"></div>
 <details><summary>受力分解 · 四节段联合求解</summary>
 <div class="terms" style="white-space:pre-line;padding:5px 0"></div>
 <small>1× 为 100 kg 参考任务标定，非个人实测。伸展力矩为正。髋部按单侧合计主动与被动力矩。外载含器械，扰动实验还计入躯干惯性。压缩分量相加后扣除腹压支撑。模型按左右对称估算，小幅剪切变化可能随募集准则反转。</small></details>
 <small>力用 N，力矩用 N·m。下行是相对基准的差值，点数值看曲线。剪切正值向前、负值向后，绝对值表示大小。被动张力为相对中立位的等效增量。四个截面均为准静态估算，不能判断损伤风险。</small>`
 $('#stackLab').after(box)
 box.querySelector('button').onclick=()=>{pause();jump(motion.start)}
 const sync=['posteriorTilt','lumbar','thoracic'].map(key=>{
  const src=$('#'+key)
  const row=document.createElement('label')
  row.style.cssText='display:flex;align-items:center;gap:10px;margin:6px 0'
  const title=key==='posteriorTilt'?'骨盆后倾':key==='lumbar'?'腰椎屈曲':'胸椎屈曲'
  row.textContent=title
  const input=document.createElement('input'),out=document.createElement('output')
  Object.assign(input,{type:'range',min:src.min,max:src.max,step:1})
  input.setAttribute('aria-label',title+' · 起拉')
  input.style.cssText='flex:1;min-width:0'
  input.oninput=()=>{pause();src.value=input.value;src.dispatchEvent(new Event('input'))}
  row.append(input,out);box.querySelector('.angles').append(row)
  return p=>{input.value=p[key];out.textContent=p[key]+'°';input.style.setProperty('--v',100*p[key]/src.max+'%')}
 })
 const rows=box.querySelector('tbody'),updates=discMetrics.map((m,j)=>{
  if(j%4===0)rows.insertRow().insertCell().textContent=m.label.split(' ')[0]
  const btn=document.createElement('button'),value=document.createElement('strong'),diff=document.createElement('small')
  btn.style.cssText='display:grid;grid-template-columns:100%;justify-items:center;gap:0;line-height:1.35;padding:3px 0;width:100%;height:auto;min-width:0;font-size:inherit;border:none;background:transparent'
  btn.setAttribute('aria-label',m.label+'曲线')
  diff.style.cssText='display:block;font-size:10px;opacity:.78'
  btn.append(value,diff)
  const td=rows.rows[Math.floor(j/4)].insertCell()
  td.style.padding='1px';td.append(btn)
  btn.onclick=()=>select(m)
  return (a,b,current)=>{
   const n=m.read(a),delta=Math.round(n-m.read(b))
   value.textContent=Math.round(n)
   value.style.color=current===m?'var(--warm)':'inherit'
   diff.textContent=delta>0?'+'+delta:String(delta)
  }
 })
 return (p,a,b,current,leg,ref)=>{
  box.querySelector('summary').textContent=a.all?'受力分解 · 17 节段联合求解':'受力分解 · 四节段联合求解'
  sync.forEach(fn=>fn(p))
  updates.forEach(fn=>fn(a,b,current))
  box.querySelector('.now').textContent='当前腰屈 '+a.lumbarDeg.toFixed(1)+'° · 胸屈 '+a.thoracicDeg.toFixed(1)+'° · 锁定归零'
  const r=a.discs[discMetrics.includes(current)?Math.floor(discMetrics.indexOf(current)/4):1]
  const round=Math.round
  const direction=r.shear<0?'向后':'向前'
  box.querySelector('.terms').textContent=[
   r.name+' · 局部轴前倾 '+(r.angle*180/Math.PI).toFixed(1)+'°',
   '剪切 '+direction+' '+round(Math.abs(r.shear))+' N · 外载 '+round(r.gravityShear)+' / 肌肉 '+round(r.muscleShear),
   '剪切分量 N · 竖脊肌 '+round(r.shearByGroup[0])+' / 内斜肌 '+round(r.shearByGroup[3])+' / 多裂肌 '+round(r.shearByGroup[5]),
   '压缩 '+round(r.compression)+' N · 外载 '+round(r.gravityCompression)+' / 肌肉 '+round(r.muscleCompression),
   '被动 '+round(r.tension)+' N · 腹压支撑 '+round(r.lift)+' N',
   '力矩 N·m · 主动 '+round(r.active+r.residualNm)+' / 被动 '+round(r.passive)+' / 腹压 '+round(r.pressure),
   '伸展力矩 N·m · 竖脊肌 '+round(r.muscleMoments[0])+' / 多裂肌 '+round(r.muscleMoments[5])+' / 腰方肌 '+round(r.muscleMoments[1]),
   '腹直肌 '+round(r.muscleMoments[2])+' / 内斜肌 '+round(r.muscleMoments[3])+' / 外斜肌 '+round(r.muscleMoments[4]),
   ...(leg.hipMoments?['单髋 N·m · 臀大肌 '+round(leg.hipMoments[0])+' / 腘绳肌 '+round(leg.hipMoments[2]),
     '大收肌 '+round(leg.hipMoments[3])+' / 长短收肌 '+round(leg.hipMoments[7])]:[]),
   '当前募集峰值 / 可用力量 '+(100*a.drive/a.backCap).toFixed(0)+'% · '+a.engine
  ].join('\n')
  box.querySelector('.note').textContent=[a.unbalanced?'力矩不闭合，仅诊断':a.exceeded?'固定力量无解，表中为完成动作所需载荷':a.scaled?'躯干需求超过设定力量，已按需适配':'',
   leg.hipExtrapolated?'屈髋超过 120°，肌力参数取 120° 边界':ref.hipExtrapolated?'基准屈髋超过 120°，肌力参数取 120° 边界':'',
   b.exceeded?'基准超限':'',a.limitedArm?'肩部力臂取采样边界':'',a.limitedBack?'背部力臂取采样边界':''].filter(Boolean).join(' · ')
 }
}
