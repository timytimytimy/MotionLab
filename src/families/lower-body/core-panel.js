import {floorTint} from '../../render/palette.js'
import {chamberState} from '../../biomechanics/human/stack.js'
const deg=x=>(x*180/Math.PI).toFixed(1)+'°'
export function stackPanel(ctx,view){
 const {$,draw,pause,signal}=ctx
 const box=document.createElement('section')
 box.id='stackLab'
 box.style.cssText='padding:8px 0;border-bottom:1px solid var(--divider);font-size:12px;line-height:1.6'
 box.style.setProperty('--floor-tint',floorTint)
 box.innerHTML=`<div class="row"><strong>三腔对位</strong><span class="grow"></span>
 <button class="showCore" aria-pressed="false" style="color:var(--warm-light)">核心透视</button>
 <button class="closeUp" aria-pressed="false">特写</button></div>
 <div class="coreBody" hidden>
 <div style="padding:6px 0"><span style="color:var(--warm-light)">● 腹横肌</span>　<span style="color:var(--cool)">● 膈肌</span>　<span style="color:var(--floor-tint)">● 盆底</span>　○ 脊柱</div>
 <div class="row"><select aria-label="脊柱形态"><option value="0">中立参考</option><option value="-.6">偏伸展</option><option value=".7">加大屈曲</option></select>
 <span class="grow"></span><button class="contract">收缩演示</button></div>
 <label style="display:flex;align-items:center;gap:8px">预紧<input aria-label="核心预紧比例" style="flex:1;min-width:0" type="range" min="40" max="100" step="5" value="100"><output>100%</output></label>
 <div class="stackRead" style="font-variant-numeric:tabular-nums;white-space:pre-line"></div>
 <small>头、胸、骨盆相对竖直方向，前倾为正。白线连接骨架控制点。曲度仅作姿态对照。位移为示意，力为等效驱动。退出透视恢复默认值。</small></div>`
 $('.refRow').before(box)
 const get=s=>box.querySelector(s),toggle=get('.showCore'),body=get('.coreBody'),lens=get('.closeUp')
 const select=get('select'),slider=get('input'),run=get('.contract')
 let show=false,close=false,timer
 function stop(){clearInterval(timer);timer=null;run.textContent='收缩演示'}
 function focus(on){
  close=on;view.focusCore?.(on)
  lens.setAttribute('aria-pressed',String(on));lens.textContent=on?'全身':'特写'
 }
 function set(on){
  show=on;body.hidden=!show;toggle.setAttribute('aria-pressed',String(on))
  toggle.textContent=show?'退出透视':'核心透视'
  if(!show){stop();if(close)focus(false);slider.value=100;select.value=0}
 }
 lens.onclick=()=>{set(true);focus(!close);draw()}
 toggle.onclick=()=>{set(!show);draw()}
 select.onchange=draw
 slider.oninput=()=>{stop();draw()}
 signal?.addEventListener('abort',stop,{once:true})
 run.onclick=()=>{
  if(timer){stop();return}
  pause();run.textContent='停止'
  slider.value=40;draw()
  timer=setInterval(()=>{
   slider.value=+slider.value+5
   if(+slider.value>=100)stop()
   draw()
  },140)
 }
 function options(settings){
  if(!show)return settings
  const factor=+slider.value/100
  const out={...settings,curve:+select.value}
  if(settings.coupling){
   out.coupling={...settings.coupling}
   for(const k of ['wall','floor','diaphragm'])out.coupling[k]*=factor
  }else out.pressure=(settings.pressure??12)*factor
  return out
 }
 function update(frame,settings,trial,open){
  if(!frame.stack)return
  if(!open&&show){set(false);return}
  if(!show)return
  select.disabled=!!frame.bending
  if(frame.bending)select.value=0
  if(frame.discs)get('small').textContent='头、胸、骨盆相对竖直方向，前倾为正。屈曲滑块优先于形态预设。白线连接控制点，位移为示意，退出透视恢复预紧和形态预设。'
  if(trial&&timer)stop()
  slider.disabled=run.disabled=!!trial
  get('output').textContent=trial?'随代偿':slider.value+'%'
  const a=frame.simulation.recruitment.l
  const c=chamberState(a,options(settings))
  frame.core={...c,show:true}
  const {head,chest,pelvis}=frame.stack
  const [wall,dome,floor]=c.travel.map(x=>(1000*x).toFixed(1))
  const [w,d,f]=c.forces.map(Math.round)
  get('.stackRead').textContent='头 '+deg(head)+'　胸 '+deg(chest)+'　骨盆 '+deg(pelvis)+'\n腹压 '+c.pressure.toFixed(1)+' kPa · 胸盆夹角 '+deg(chest-pelvis)+'\n腹横肌等效内收 '+wall+' mm · 环向 '+w+' N\n膈顶下移 '+dome+' mm · '+d+' N　盆底上提 '+floor+' mm · '+f+' N'
 }
 return {options,update,reset:()=>set(false)}
}
