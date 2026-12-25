import {levels} from '../../biomechanics/human/column.js'
const fixed=(x,n=0)=>Number.isFinite(x)?x.toFixed(n):'—'
const pct=x=>x==null?'—':fixed(100*x)+'%'
export function columnPanel(ctx,apply){
 const {$,draw,jump}=ctx
 const box=document.createElement('section')
 box.style.cssText='margin:9px 0;padding:10px;border:1px solid var(--divider);border-radius:10px;font-size:12px;line-height:1.65;font-variant-numeric:tabular-nums'
 box.innerHTML=`<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;justify-content:space-between">
 <label><input type="checkbox" data-key="column"> <strong>17 节段脊柱实验 · V58</strong></label>
 <button type="button" class="demo">180 kg 突然弯腰</button></div>
 <div class="lab" hidden>
 <small>示例设置 1.8× 力量、12 kPa、单手 1000 N，保留当前起拉姿态。</small>
 <div class="controls"></div>
 <label><input type="checkbox" data-key="collapse"> 起拉时腹压骤降</label>
 <div class="pulse"><div class="sliders"></div>
 <label><input type="checkbox" data-key="compensate"> 允许提髋、膝后移代偿</label>
 <div style="display:flex;gap:5px;margin:6px 0"><button class="run">重播</button><button class="before">扰动前</button><button class="after">扰动后</button></div>
 <div class="live"></div><div class="control"></div></div>
 <div class="alert" style="color:var(--warm)"></div>
 <div class="row"><select aria-label="检查椎间节段"></select><strong class="share"></strong></div>
 <div class="terms" style="white-space:pre-line"></div>
 <div style="display:flex;gap:2px;margin:6px 0"><div class="anterior"></div><div class="posterior"></div></div>
 <small>椎间盘两半区平均法向应力，压缩为正。髓核与纤维环采用简化材料参数，后缘伸长按屈曲几何估算。不能用于判断损伤。</small>
 <details><summary>17 节段负荷表 · 点击行查看</summary>
 <table style="width:100%;text-align:right;font-size:inherit"><thead><tr><th>节段</th><th>力矩</th><th>压缩</th><th>剪切</th><th>被动</th></tr></thead><tbody></tbody></table>
 <small>力矩 N·m，力 N。被动占比仅在净伸展需求超过 1 N·m 时计算。各节段共用一组肌束。</small></details>
 <details><summary>模型和限制</summary>突发屈曲用单自由度扰动与延迟反馈估算，按实际姿态对躯干分段质心做二阶差分。杠铃按重力加载，髋膝采用预设响应，足底与四肢逐帧准静态求解。疲劳在一次回放内累积，重播重置。局部裕量按上段刚体小角度扰动计算，等于局部刚度减重力切线项。负值表示局部回复不足，不代表全脊柱稳定性。组织分担和肩带传力采用参考参数。握力超限时保留所需载荷。无骤降对照只把降幅设为零，初始疲劳与姿态设置相同。下方张力表沿用所选基准。</details>
 </div>`
 $('#stackLab').after(box)
 const get=q=>box.querySelector(q)
 const key=k=>get('[data-key="'+k+'"]')
 const picker=get('select')
 let index=1,settings={}
 const rows=levels.map((name,i)=>{
  picker.add(new Option(name,String(i)))
  const tr=get('tbody').insertRow(),b=document.createElement('button')
  b.textContent=name;b.style.cssText='font-size:inherit;padding:2px;min-width:0;height:auto'
  tr.insertCell().append(b)
  tr.onclick=()=>{index=i;picker.value=i;draw()}
  const cells=Array.from({length:4},()=>tr.insertCell())
  return d=>{
   tr.style.color=i===index?'var(--warm)':'inherit'
   ;[fixed(d.moment,1),fixed(d.compression),fixed(d.shear),pct(d.fraction)].forEach((x,k)=>cells[k].textContent=x)
  }
 })
 picker.value=1
 picker.onchange=()=>{index=+picker.value;draw()}
 const ranges=[['kg','杠铃 kg',60,250,5,100],['onset','触发秒数',.2,1.25,.01,.48],['loss','腹压降幅 %',0,95,5,65],['initial','初始疲劳 %',0,60,5,15]]
 for(const [k,title,min,max,step] of ranges){
  const row=document.createElement('label')
  row.style.cssText='display:grid;grid-template-columns:auto 1fr 38px;align-items:center;gap:8px;margin:5px 0'
  row.innerHTML=title+'<input style="min-width:0;width:100%" type="range" data-key="'+k+'" min="'+min+'" max="'+max+'" step="'+step+'"><output style="text-align:right"></output>'
  get(k==='kg'?'.controls':'.sliders').append(row)
 }
 const restore=o=>{
  settings=o
  for(const [k,,min,max,,def] of ranges){
   const r=key(k);r.value=o[k]??def;r.nextElementSibling.textContent=r.value
   r.style.setProperty('--v',100*(+r.value-min)/(max-min)+'%')
  }
  for(const k of ['column','collapse','compensate'])key(k).checked=o[k]??(k==='compensate')
  get('.lab').hidden=!o.column;get('.pulse').hidden=!o.collapse
 }
 for(const node of box.querySelectorAll('input'))node.oninput=()=>{
  ctx.pause()
  apply({...settings,[node.dataset.key]:node.type==='range'?+node.value:node.checked})
  draw()
 }
 const play=()=>{jump(.04);$('#play').click()}
 get('.demo').onclick=()=>{
  apply({...settings,column:true,kg:180,collapse:true,power:1.8,initial:15,loss:65,onset:.48,compensate:true,
    gripLimit:1000,pressure:12,fixedCapacity:false,backLimit:100,limit:100})
  play()
 }
 get('.run').onclick=play
 get('.before').onclick=()=>jump((settings.onset-.04)/4)
 get('.after').onclick=()=>jump((settings.onset+.32)/4)
 function update(k,control){
  if(!k.all)return
  const d=k.all[index],e=k.event
  if(e)get('.live').textContent=fixed(e.seconds,2)+' s · 腹压 '+fixed(k.air.pressure,1)+' kPa · 疲劳 '+pct(e.fatigue)+' · 额外腰屈 '+fixed(e.extra,1)+'° · 提髋 '+fixed(e.hipDelta,1)+' cm · 共收缩驱动 '+pct(e.activation)
  if(e){
   const ref=control?.all?.[index]
   const delta=ref?d.compression-ref.compression:null
   get('.control').textContent=ref?'同起始疲劳、无骤降 · '+d.name+' 压缩 '+fixed(ref.compression)+' N · 差值 '+(delta>0?'+':'')+fixed(delta)+' N':''
  }
  get('.alert').textContent=[k.unbalanced?'未平衡 · 最大缺口 '+fixed(k.residual,1)+' N·m，以下为诊断估计':k.exceeded?'肌力不足，以下为需求':k.scaled?'超过当前力量，已按需适配':'',
    !k.gripOk?'超过握力上限':'',settings.gripLimit===1000?'单手上限 1000 N（助力带假设）':''].filter(Boolean).join(' · ')
  get('.share').textContent='被动分担 '+pct(d.fraction)
  const part=(name,m,r)=>name+' '+fixed(m,1)+' N·m / '+fixed(m/r)+' N'
  get('.terms').textContent=[
   '最低力量 '+fixed(k.minPower,2)+'× · 可用 '+fixed(k.backCap,2)+'×',
   '当前解峰值 '+fixed(k.drive,2)+'× · '+['竖脊肌','腰方肌','腹直肌','腹内斜肌','腹外斜肌','多裂肌','肋间肌','颈胸肌'][k.peakGroup],
   '压缩 '+fixed(d.compression)+' N · 剪切 '+fixed(d.shear)+' N',
   '髓核估压 '+fixed(d.stress.nucleus,2)+' MPa · 后缘伸长 '+pct(d.stress.posteriorStretch),
   '后环轴向纤维拉应力 '+fixed(d.stress.peakTension,2)+' MPa',
   '重力矩 '+fixed(d.gravityMoment,1)+' N·m · 肩带传力 '+fixed(d.transferN)+' N',
   '总需求 '+fixed(d.moment,1)+' N·m · 惯性项 '+fixed(d.inertia,1),
   '主动 '+fixed(d.active+d.residualNm,1)+' · 被动 '+fixed(d.passive,1)+' · 腹压 '+fixed(d.pressure,1)+' N·m',
   part('韧带',d.ligament,.035)+' · '+part('筋膜',d.fascia,.065),
   part('被动肌肉',d.muscle,.05)+' · 椎间盘 '+fixed(d.disc,1)+' N·m',
   '局部刚度 '+fixed(d.stiffness)+' · 裕量 '+fixed(d.margin)+' N·m/rad',
   '肌肉 '+fixed(d.activeK)+' · 被动 '+fixed(d.tangent)+' · 腹压 '+fixed(d.pressureK)
  ].join('\n')
  for(const [sel,label,v] of [['.anterior','前区',d.stress.front],['.posterior','后区',d.stress.rear]]){
   const cell=get(sel)
   cell.style.cssText='flex:1;padding:6px;text-align:center;border-radius:6px;background:rgba('+(v<0?'70,153,233':'255,95,49')+','+Math.min(.86,.08+.09*Math.abs(v))+')'
   cell.textContent=label+' '+fixed(v,2)+' MPa'
  }
  if(get('details').open)rows.forEach((fn,i)=>fn(k.all[i]))
 }
 get('details').ontoggle=()=>{if(get('details').open)draw()}
 return {restore,update}
}
