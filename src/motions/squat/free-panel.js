import {contactControls} from './forward/contact-panel.js'
import {forwardClient} from './forward/client.js'
import {comparison} from './forward/comparison.js'

// Display the solved samples on the existing editor clock, not a second loop.
export function mountFree(ctx,model,startView,endView){
 const {$,all,signal,jump,pause}=ctx
 const box=document.createElement('section')
 box.id='freeSquat'
 box.style.cssText='padding:8px 0;font-size:12px;line-height:1.55;border-bottom:1px solid var(--divider)'
 box.innerHTML=`<div class="row"><strong>髋膝踝联动</strong><span class="grow"></span>
 <select class="loss" aria-label="三关节核心松弛程度"><option value=".2">明显松弛</option><option value=".1">轻微松弛</option><option value="0">持续预紧</option></select>
 <button type="button" class="run" style="color:var(--warm-light)">三维代偿</button></div>
 <div role="status"></div><div class="read" style="white-space:pre-line;font-variant-numeric:tabular-nums"></div>`
 const url=globalThis.motionLabSolvers?.mujoco
 const client=url?forwardClient(url,model,signal):null
 const engine=document.createElement('select')
 engine.setAttribute('aria-label','髋膝踝物理后端')
 engine.innerHTML='<option value="contact">MuJoCo 杠背接触</option><option value="mj">V63 刚性随背</option><option value="light">轻量版</option>'
 if(client){
  box.querySelector('strong').after(engine)
  box.firstElementChild.style.flexWrap='wrap'
 }
 const controls=client?contactControls(box):null
 const chart=client?comparison(box,jump,ctx.playing):null
 $('.refRow').before(box)
 const select=box.querySelector('select.loss'),btn=box.querySelector('button'),status=box.querySelector('[role=status]'),read=box.querySelector('.read')
 const strip=document.createElement('div')
 strip.id='freeClock'
 strip.style.cssText='font-size:12px;line-height:1.5;text-align:center;font-variant-numeric:tabular-nums'
 strip.innerHTML='<div class="row"><button>松弛</button><button>杠最前</button><button>恢复</button><span class="grow"></span><button>退出代偿</button></div><output></output>'
 strip.hidden=true
 $('.phases').after(strip)
 const [early,peak,late,exit]=strip.querySelectorAll('button')
 const output=strip.querySelector('output')
 let latest,signature,rows,peakIndex,ticket=0,working=false,oldSpeed,oldDisplay,version=0
 const usingMJ=()=>!!client&&engine.value!=='light'
 const contact=()=>!!client&&engine.value==='contact'
 const hint=()=>{controls?.show(contact());status.textContent=(usingMJ()?'MuJoCo 实验 · ':'')+'当前底部 · 固定 1× · 100–350 ms 背伸下降 '+Math.round(+select.value*100)+'%，腹部下降 '+Math.round(+select.value*250)+'%'}
 hint()
 const times=()=>[0,.06,peakIndex/200,.5,1].sort((a,b)=>a-b)
 const reset=()=>{
  if(working&&usingMJ())client.dispose()
  chart?.hide()
  ticket++;working=false;btn.disabled=select.disabled=engine.disabled=false;controls?.lock(false)
  if(rows){
   rows=null
   $('#speed').value=oldSpeed
   for(const [el,value] of oldDisplay)el.style.display=value
   strip.hidden=true;endView()
  }
  read.textContent='';btn.textContent='三维代偿';hint()
 }
 function leave(){pause();reset();jump(.5)}
 exit.onclick=leave
 early.onclick=()=>jump(.06)
 peak.onclick=()=>jump(peakIndex/200)
 late.onclick=()=>jump(.5)
 select.onchange=engine.onchange=hint
 btn.onclick=async()=>{
  if(rows)return leave()
  pause()
  const id=++ticket
  const mj=usingMJ()
  working=true;btn.disabled=select.disabled=engine.disabled=true;controls?.lock(true)
  try{
   let samples=[],timing
   if(mj){
    status.textContent=contact()?'正在计算杠背接触、双手反力和 V63 对照…':'MuJoCo · 本机计算 201 帧及下肢反馈对照…'
    const response=await client.solve(latest,+select.value,contact()?controls.values():null)
    if(id!==ticket||signal.aborted)return
    samples=response.frames
    timing=response.timing
   }else{
    const solve=model.free({...latest},+select.value)
    for(let j=0;j<=200;){
     status.textContent='正在求解 '+j+' / 201 帧'
     await new Promise(resolve=>setTimeout(resolve,0))
     if(id!==ticket||signal.aborted)return
     const before=performance.now()
     do{samples.push(solve.next().value);j++}while(j<=200&&performance.now()-before<18)
    }
   }
   peakIndex=+select.value||contact()?samples.reduce((best,a,i)=>a.bar>samples[best].bar?i:best,0):0
   if(mj)chart.show(samples,peakIndex,timing)
   rows=samples;version++;working=false
   btn.disabled=false;btn.textContent='退出代偿'
   oldSpeed=$('#speed').value;$('#speed').value='.5'
   oldDisplay=all('.refRow,.strengthLine,#effortLab,.ml-plan,#axisBox,.regular-upper,.phases,.marks').map(el=>[el,el.style.display])
   for(const [el] of oldDisplay)el.style.display='none'
   strip.hidden=false
   startView()
   hint();status.textContent+=mj?' · 足底接触求解':' · 基准为初始帧，足底固定'
   jump(0)
   $('.stage').scrollIntoView({block:'nearest'})
   $('#play').click()
  }catch(e){
   if(id!==ticket||signal.aborted)return
   reset();status.textContent=e.message+(mj?' · 可切换轻量版':'')
  }
 }
 function update(p,t,open){
  latest=p
  const key=JSON.stringify(p)
  if((working||rows)&&(!open||key!==signature))reset()
  signature=key
  if(!rows)return null
  const i=Math.round(t*200),r=rows[i],a=rows[0],f=x=>x.toFixed(2)
  const delta=k=>f(r.metrics.l[k]-a.metrics.l[k])
  output.textContent=r.ms+' ms · 杠移 '+f(r.bar)+' mm · 股四 '+Math.round(r.result.sums[1])+' N · 臀大 '+Math.round(r.result.sums[0])+' N'
  output.style.whiteSpace='pre-line'
  output.textContent+='\nΔ 屈髋 '+delta('hipAngle')+'° · 屈膝 '+delta('kneeAngle')+'° · 踝背屈 '+delta('shinAngle')+'°'
  read.textContent='躯干前倾 '+f(r.metrics.pitch)+'°　腹压 '+f(r.pressure)+' kPa\n人杠重心位移 '+f(1000*r.com)+' mm　足压位移 '+f(1000*(r.z-a.z))+' mm'
  if(r.rack)output.textContent+='\n沿背 '+f(1000*(r.rack.travel-a.rack.travel))+' mm · 滚转 '+f((r.rack.roll-a.rack.roll)*180/Math.PI)+'°'
  if(r.reference){
   chart.update(i,r,a)
   const torque=r.feedback.slice(1).map((x,j)=>f(x-a.feedback[j+1]))
   read.textContent+='\n腰椎屈曲变化 '+f((r.lumbar-a.lumbar)*180/Math.PI)+'° · 单侧反馈力矩变化 N·m\n髋 '+torque[0]+'　膝 '+torque[1]+'　踝 '+torque[2]
  }
  return {rows,index:i,current:r,initial:a,version}
 }
 return {update,reset,get active(){return !!rows},
  keyTime(t,dir){return rows?(dir>0?times().find(x=>x>t+1e-6)??1:times().reverse().find(x=>x<t-1e-6)??0):undefined}}
}
