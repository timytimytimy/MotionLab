import {mountRelease} from './release-panel.js'
const fields=[
 ['wall','腹横肌等效驱动',.5,.2,.8,.05],['diaphragm','膈肌驱动',.5,.2,.8,.05],
 ['floor','盆底驱动',.5,.2,.8,.05],['preload','单手预紧 N',0,-25,10,1],
 ['backK','背部刚度 N/m',120000,60000,200000,10000],['share','肩胛载荷比例',.02,0,.1,.01]
]
export function validateCoupling(input){
 const values={coupled:true}
 for(const [k,,v,lo,hi] of fields){
  const x=input[k]===undefined?v:input[k]
  if(!Number.isFinite(x)||x<lo||x>hi)throw Error('联合模型输入无效 '+k)
  values[k]=x
 }
 return values
}
const fmt=(x,n=1)=>Number.isFinite(x)?x.toFixed(n):'—'
export function mountCoupling(host,model,motion,onchange){
 const area=document.createElement('section')
 area.innerHTML=`<label class="row"><input type="checkbox" id="coupleSquat"> 联合求解 · 杠背接触与主动腹压</label>
 <div hidden><div class="supportRead"></div><details><summary>接触与腹部驱动</summary>
 ${fields.map(([k,label,v,min,max,step])=>`<label style="display:grid;grid-template-columns:1.6fr 1fr 4em;align-items:center">${label}<input type="range" min="${min}" max="${max}" step="${step}" value="${v}" data-var="${k}"><output style="text-align:right"></output></label>`).join('')}
 <small>负值为下拉。左右对称，肩胛载荷比例为背部总载荷中传至双侧肩胛的假设份额。预设基准采用默认联合参数。</small></details>
 <details class="linkedTrial"><summary>底部联合扰动 · 实时计算</summary>
 <div>当前杠位的标准底部 · 独立于主时间轴</div>
 <div class="row"><select aria-label="联合实验背肌降幅"><option value=".2">背肌降 20%</option><option value=".1">背肌降 10%</option><option value="0">持续预紧</option></select><span class="grow"></span><output></output></div>
 <svg viewBox="0 0 310 96" style="width:100%" aria-label="腰椎相对前屈曲线"></svg>
 <input type="range" aria-label="联合实验时间" min="0" max="160" value="40" style="width:100%">
 <div class="trialRead" style="white-space:pre-line"></div>
 <small>实线为 15 N·m 外扰，虚线为无扰动。小角度三自由度模型，背肌按初始肌力容量估算，肩臂和腿按选中时刻做准静态估算。未用人体数据标定。</small>
 </details></div>`
 host.append(area)
 const release=mountRelease(host,model)
 const get=s=>area.querySelector(s),toggle=get('input'),body=get('div'),vars=[...area.querySelectorAll('[data-var]')]
 const trial=get('.linkedTrial'),time=trial.querySelector('input'),loss=trial.querySelector('select')
 let config,lastP,timer,plotTimer
 function read(){
  const c=Object.fromEntries(vars.map(e=>[e.dataset.var,+e.value]))
  onchange(toggle.checked?validateCoupling(c):undefined)
 }
 toggle.onchange=read
 for(const e of vars)e.oninput=()=>{e.nextElementSibling.value=e.value;clearTimeout(timer);timer=setTimeout(read,110)}
 function restore(c){
  clearTimeout(timer);config=c;toggle.checked=!!c;body.hidden= !c
  for(const el of host.querySelectorAll('#abP,#handF'))el.hidden=el.disabled=!!c
  if(c)for(const v of vars){v.value=c[v.dataset.var];v.nextElementSibling.value=v.value}
 }
 function plot(){
  if(!config||!lastP||!trial.open)return
  const p=motion.makePreset(lastP.rack),pitch=model.measure(p,.5).pitch
  const r=model.local.queryState({...config,rack:p.rack,pitch,trial:true,loss:+loss.value,index:+time.value})
  const readout=get('.trialRead'),svg=trial.querySelector('svg')
  trial.querySelector('output').value=(time.value*10)+' ms'
  if(!r?.frame){
   svg.innerHTML=''
   readout.textContent=r?.pending?'正在求解…':'超出模型范围或求解器未加载'
   return
  }
  const f=r.frame,g=model.supportAt(p,f.barMm),original=model.supportAt(p,0)
  const peak=Math.max(...r.rows.map(x=>x.lumbar)),unit=70/Math.max(1,Math.ceil(peak))
  const path=rows=>rows.map((x,i)=>(i?'L':'M')+(24+i*1.72)+' '+(79-unit*x.lumbar)).join(' ')
  svg.innerHTML=`<g stroke="currentColor" fill="none"><path opacity=".3" d="M24 7V79H300"/><path d="${path(r.rows)}" stroke-width="2"/><path d="${path(r.ref)}" stroke-dasharray="4 3"/><path opacity=".6" d="M${24+time.value*1.72} 7V79"/></g><g fill="currentColor" font-size="10"><text x="2" y="12">${Math.ceil(peak)}°</text><text x="14" y="92">0</text><text x="270" y="92">1.6 s</text></g>`
  readout.textContent=`腰椎 ${fmt(f.lumbar,2)}° · 胸椎 ${fmt(f.thoracic,2)}° · 肩胛 ${fmt(f.scapula,2)}°
杠前移 ${fmt(f.barMm)} mm · 单髋力矩变化 ${fmt(f.hipNm)} N·m
腹压 ${fmt(f.pressure,2)} kPa · 单手 ${fmt(f.hand)} N
背肌驱动 ${fmt(100*f.drive)}% · 静态维持需 ${fmt(100*r.hold)}%
单侧估计 · 当前 / 静态维持 N
${r.posterior.map((m,i)=>['髂肋肌','最长肌','多裂肌'][i]+' '+fmt(m.active)+' / '+fmt(m.hold)).join('\n')}
${r.arm?'单侧三角肌中束 '+fmt(r.arm[13])+' N · 上斜方肌 '+fmt(r.arm[1]+r.arm[3])+' N':'肩部无可行解'}
单侧股四 ${fmt(original?.[1],0)} → ${fmt(g?.[1],0)} N
单侧臀大肌 ${fmt(original?.[0],0)} → ${fmt(g?.[0],0)} N`
 }
 trial.ontoggle=plot;loss.onchange=plot
 time.oninput=()=>{clearTimeout(plotTimer);plotTimer=setTimeout(plot,90)}
 return {restore,render(p,a){
  lastP=p
  release(p)
  if(!config)return
  const link=a.link
  get('.supportRead').innerText=link?`腹压 ${fmt(link.air.pressure,2)} kPa · 单手 ${fmt(link.load.hand)} N · 上背 ${fmt(link.load.back)} N
环向 / 膈肌 / 盆底等效主动输出 ${link.air.active.map(v=>fmt(v,0)).join(' / ')} N`:''
  plot()
 }}
}
