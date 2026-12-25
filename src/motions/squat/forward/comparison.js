import {contactReadout} from './contact-panel.js'
// Both plots and the main clock use the same frame index. Timing stays local.
export function comparison(box,jump,playing){
 const ui=document.createElement('section')
 ui.style.cssText='margin:8px 0;font-size:13px;line-height:1.6;font-variant-numeric:tabular-nums'
 ui.hidden=true
 ui.innerHTML=`<div style="display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap">
 <strong>杠铃前移 · mm</strong><span><b style="color:var(--guide-accent)">━ MuJoCo</b>　<span style="color:var(--down)">┄ <span class="baseline">轻量版</span></span></span></div>
 <svg viewBox="0 0 320 86" role="img" aria-label="四秒杠铃前移对照曲线" style="display:block;width:100%;cursor:pointer">
 <path stroke="currentColor" opacity=".3"/><path fill="none" stroke="var(--down)" stroke-width="1.8" stroke-dasharray="4 3"/>
 <path fill="none" stroke="var(--guide-accent)" stroke-width="2"/><line y1="6" y2="68" stroke="currentColor" opacity=".65"/>
 <g fill="currentColor" font-size="11"><text x="0" y="13"/><text x="0" y="67"/><text x="33" y="83">0 s</text><text x="169" y="83">2 s</text><text x="298" y="83">4 s</text></g></svg>
 <div class="now"></div><div class="peak"></div><div class="held"></div>
 <details style="margin-top:6px"><summary>本机性能与模型范围</summary>
 <div class="timer"></div><div class="fps"></div>
 <span class="scope"></span>髋膝踝通过反馈力矩纠偏，肌力为逐帧估计。曲线各自从初始帧计零。计时包含加载、对照和帧组装。</details>`
 box.append(ui)
 const get=s=>ui.querySelector(s)
 const svg=get('svg'),[axis,old,current]=svg.querySelectorAll('path'),[hi,lo]=svg.querySelectorAll('text')
 const x=i=>34+281*i/200
 svg.onclick=e=>{
  const r=svg.getBoundingClientRect()
  jump(Math.min(1,Math.max(0,((e.clientX-r.left)*320/r.width-34)/281)))
 }
 const contact=contactReadout(ui,jump)
 let start,draws,last,baseline
 function show(rows,peak,timing){
  contact.show(rows)
  baseline=rows[0].rack?'V63 固定':'轻量版'
  get('.baseline').textContent=baseline
  get('.scope').textContent=rows[0].rack?'对称屈伸，上背两侧接触。初始坡度、摩擦、滚阻、双手刚度均为实验假设。稳杠减弱从 100 ms 开始，极低摩擦仅用于边界试验。':'杠铃刚性随背。冻结对照停用下肢反馈更新，保留关节刚度与腰背反馈。'
  const values=rows.flatMap(f=>[f.bar,f.reference.bar])
  const max=Math.max(.1,...values),min=Math.min(-.1,...values)
  const y=v=>7+59*(max-v)/(max-min)
  const line=read=>rows.map((f,i)=>(i?'L':'M')+x(i)+' '+y(read(f))).join('')
  old.setAttribute('d',line(f=>f.reference.bar))
  current.setAttribute('d',line(f=>f.bar))
  axis.setAttribute('d','M34 '+y(0)+'H315')
  hi.textContent=max.toFixed(1);lo.textContent=min.toFixed(1)
  const ref=rows.reduce((a,b)=>a.reference.bar>b.reference.bar?a:b)
  const p=rows[peak]
  get('.peak').textContent=Math.max(max,-min)>.1?'前移峰值 '+p.bar.toFixed(2)+' mm / '+p.ms+' ms · '+baseline+' '+ref.reference.bar.toFixed(2)+' mm / '+ref.ms+' ms':'持续预紧 · 无明显前移'
  get('.held').textContent=timing.frozen==null?'':'1 秒时 · 主动纠偏 '+rows[50].bar.toFixed(2)+' mm，冻结下肢反馈 '+timing.frozen.toFixed(2)+' mm'
  const ms=x=>Math.round(x)+' ms'
  get('.timer').textContent=(timing.cold?'首次':'复算')+'共 '+ms(timing.total)+' · 201 帧 · 正向动力学 '+ms(timing.physics)+' · 肌肉募集 '+ms(timing.muscles)
  get('.fps').textContent='播放满 1 秒显示回放帧率'
  start=last=0
  ui.hidden=false
 }
 function update(i,r,a){
  contact.update(r.rack,a.rack)
  const cursor=get('line')
  cursor.setAttribute('x1',x(i));cursor.setAttribute('x2',x(i))
  get('.now').textContent='当前 '+r.bar.toFixed(2)+' mm · '+baseline+' '+r.reference.bar.toFixed(2)+' mm · 前倾变化 '+(r.metrics.pitch-a.metrics.pitch).toFixed(2)+'°'
  const now=performance.now()
  if(!playing()||document.hidden){start=0;return}
  if(!start){start=last=now;draws=0;return}
  if(now-last>3){draws++;last=now}
  if(now-start>=1000){
   get('.fps').textContent='主视图更新 '+(1000*draws/(now-start)).toFixed(1)+' 帧/秒'
   start=now;draws=0
  }
 }
 return {show,update,hide(){ui.hidden=true}}
}
