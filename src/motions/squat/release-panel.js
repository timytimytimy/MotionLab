import {groups} from '../../families/lower-body/recruit.js'
import {upper} from './upper.js'
const labels=[...groups,...upper].map(g=>g.label).concat('多裂肌')
const fmt=(x,n=1)=>Number.isFinite(x)?x.toFixed(n):'—'
export function mountRelease(host,model){
 const el=document.createElement('details')
 el.className='release-lab'
 el.innerHTML=`<summary style="cursor:pointer;padding:7px 0"><strong>核心突然松弛 · 全身动态回放</strong></summary>
 <div>当前深蹲底部 · 100 kg · 固定 1× · 默认联合参数</div>
 <div class="row"><select aria-label="背伸与腹部驱动下降幅度"><option value=".2">背伸 −20% · 腹部 −50%</option><option value=".1">背伸 −10% · 腹部 −25%</option><option value="0">对照 · 持续预紧</option></select>
 <button type="button" class="play">慢放</button><button type="button" class="peak">最前</button></div>
 <div class="status" role="status"></div>
 <section hidden>
 <svg viewBox="0 0 320 116" style="display:block;width:100%" aria-label="侧面姿态与位移曲线"></svg>
 <div style="text-align:right"><span style="color:var(--warm)">杠心</span>　<span style="color:var(--cool)">足压中心</span>　相对初始位移 mm</div>
 <input aria-label="全身动态时间" type="range" min="0" max="80" step="1" style="width:100%">
 <div class="reading" style="white-space:pre-line;font-variant-numeric:tabular-nums"></div>
 <small>100–350 ms 降低驱动，随后恢复。阴影为降幅指令，虚线为初始姿态。下肢位置固定，张力随惯性与接触重算。独立于主动画。</small>
 <div class="row"><select class="trace" aria-label="张力曲线肌群">${labels.map((n,i)=>'<option value="'+i+'" '+(i===1?'selected':'')+'>'+n+'</option>').join('')}</select> <output></output></div>
 <svg class="tension" viewBox="0 0 320 66" style="display:block;width:100%" aria-label="肌群张力曲线"></svg>
 <div class="release-values" style="display:grid;grid-template-columns:1.55fr 1fr 1fr 1fr;text-align:right;font-variant-numeric:tabular-nums;line-height:1.9"></div>
 <small class="note"></small></section>`
 host.append(el)
 const get=s=>el.querySelector(s),slider=get('input'),play=get('.play'),loss=get('select'),chart=get('svg')
 const order=[1,0,2,3,19,21,22,23,47,24,...labels.map((_,i)=>i).filter(i=>![1,0,2,3,19,21,22,23,47,24].includes(i))]
 get('.release-values').innerHTML='<b style="text-align:left">左侧主动 N</b><b>初始</b><b>当前</b><b>变化</b>'+order.map(i=>'<span style="text-align:left">'+labels[i]+'</span><span></span><span></span><span></span>').join('')
 const cells=get('.release-values').children
 let p,key,rows,peak,anim,plot,request=0
 function stop(){cancelAnimationFrame(anim);play.textContent='慢放';anim=null}
 function seek(){
  if(!rows)return
  const i=+slider.value,r=rows[i],a=rows[0]
  chart.innerHTML=plot(i)
  const index=+get('.trace').value,series=rows.map(f=>f.sums[index])
  const valid=series.filter(Number.isFinite)
  const lo=Math.min(...valid),hi=Math.max(...valid)
  get('output').textContent=fmt(series[i])+' N'
  const path=series.map((v,k)=>Number.isFinite(v)?((k&&Number.isFinite(series[k-1])?'L':'M')+(52+3.2*k)+' '+(54-44*(v-lo)/Math.max(1,hi-lo))):'').join(' ')
  get('.tension').innerHTML=valid.length?`<rect x="68" y="6" width="40" height="52" fill="var(--warm)" opacity=".12"/><g fill="currentColor" font-size="10"><text y="12">${fmt(hi)}</text><text y="56">${fmt(lo)}</text></g><path fill="none" stroke="var(--warm)" stroke-width="2" d="${path}"/><path stroke="currentColor" d="M${52+i*3.2} 4V60"/>`:''

  get('.reading').textContent=r.ms+' ms　躯干前倾 '+fmt(r.pitch,2)+'°　腹压 '+fmt(r.pressure)+' kPa\n杠心位移 '+fmt(r.bar)+' mm　足压位移 '+fmt((r.z-a.z)*1000)+' mm\n地面力　竖直 '+fmt(r.F,0)+' N　向前 '+fmt(r.forward,0)+' N\n'+(r.error||'')
  order.forEach((j,k)=>{
   const u=a.sums[j],v=r.sums[j],d=Number.isFinite(u)&&Number.isFinite(v)?v-u:NaN
   const c=5+4*k
   cells[c].textContent=fmt(u);cells[c+1].textContent=fmt(v)
   cells[c+2].textContent=(d>.05?'+':'')+fmt(d)
   cells[c+2].style.color=d>.05?'var(--warm)':d<-.05?'var(--cool)':''
  })
 }
 function calculate(){
  stop()
  const token=++request
  rows=null;get('section').hidden=true;play.disabled=get('.peak').disabled=true
  if(!p||!el.open)return
  get('.status').textContent='正在重算 81 帧…'
  setTimeout(()=>{
   if(token!==request)return
   try{
    const g=model.geometry(p,.5)
    rows=model.release(p,+loss.value)
    peak=rows.reduce((best,r,i)=>r.bar>rows[best].bar?i:best,0)
    const bars=rows.map(r=>r.bar),cop=rows.map(r=>1000*(r.z-rows[0].z))
    const bound=Math.max(5,Math.ceil(Math.max(...bars.concat(cop).map(Math.abs))/5)*5)
    const x=i=>135+i*2.2,y=v=>54-42*v/bound
    const path=a=>a.map((v,i)=>(i?'L':'M')+x(i)+' '+y(v)).join(' ')
    const point=v=>(50+v.z*125)+','+(106-v.y*125)
    const {A,K,H}=g.legs.l
    const body=r=>point(A)+' '+point(K)+' '+point(H)+' '+point({z:g.bar.z+r.bar/1000,y:r.height})
    const bg=`<g stroke="currentColor" fill="none" opacity=".4"><polyline points="${body(rows[0])}" stroke-dasharray="3 2"/><path d="M37 106H73 M135 54H311"/></g>
    <rect x="146" y="12" width="27.5" height="84" fill="var(--warm)" opacity=".12"/>
    <g fill="currentColor" font-size="9"><text x="104" y="16">+${bound}</text><text x="104" y="95">−${bound}</text><text x="134" y="111">0</text><text x="288" y="111">1.6 s</text></g>
    <g fill="none" stroke-width="1.8"><path stroke="var(--cool)" d="${path(cop)}"/><path stroke="var(--warm)" d="${path(bars)}"/></g>`
    plot=i=>bg+`<polyline points="${body(rows[i])}" stroke="currentColor" fill="none" stroke-width="3"/><circle cx="${50+125*(g.bar.z+bars[i]/1000)}" cy="${106-125*rows[i].height}" r="5" fill="var(--warm)"/><circle cx="${50+125*rows[i].z}" cy="106" r="3" fill="var(--cool)"/><path d="M${x(i)} 8V99" stroke="currentColor"/><circle cx="${x(i)}" cy="${y(bars[i])}" r="3" fill="var(--warm)"/>`
    get('.status').textContent='最大前移 '+fmt(rows[peak].bar)+' mm · '+rows[peak].ms+' ms'+(rows.some(r=>r.limited.length)?' · 部分关节采用边界近似':'')
    get('.note').textContent='对称估算。肩臂按等效重力重算。横线表示该帧无解。模型未经个人测力标定。'
    slider.value=peak;get('section').hidden=false;play.disabled=get('.peak').disabled=false
    seek()
   }catch(e){get('.status').textContent=e.message}
  },30)
 }
 get('.trace').onchange=seek
 slider.oninput=()=>{stop();seek()}
 get('.peak').onclick=()=>{stop();slider.value=peak;seek()}
 play.onclick=()=>{
  if(anim)return stop()
  const start=performance.now()
  function tick(now){
   if(!el.isConnected||!el.open)return stop()
   const i=Math.min(80,Math.max(0,Math.floor((now-start)/80)))
   if(+slider.value!==i){slider.value=i;seek()}
   if(i===80)return stop()
   anim=requestAnimationFrame(tick)
  }
  play.textContent='停止';anim=requestAnimationFrame(tick)
 }
 el.ontoggle=loss.onchange=calculate
 return pose=>{
  const id=JSON.stringify([pose,model.local.canCouple])
  if(key!==id){p={...pose};key=id;calculate()}
 }
}
