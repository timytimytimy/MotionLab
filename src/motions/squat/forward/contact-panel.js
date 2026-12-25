// Only inputs to the contact experiment. Each solve starts from the same
// loaded pose and resets the grip controller before the 100 ms perturbation.
export function contactControls(box){
 const group=document.createElement('div')
 group.style.cssText='display:flex;flex-wrap:wrap;gap:6px;margin:6px 0'
 group.innerHTML=`<select aria-label="杠背摩擦系数">
 <option value=".45">摩擦 μ 0.45</option><option value=".06">低摩擦 μ 0.06</option><option value=".01">极低摩擦 μ 0.01</option></select>
 <select aria-label="双手稳杠"><option value="1">双手稳杠 100%</option><option value=".45">稳杠降至 45%</option></select>
 <select aria-label="承托面初始坡度"><option value="-2.5">后倾 2.5°</option><option value="0">水平承托</option><option value="-4">后倾 4°</option></select>`
 box.firstElementChild.after(group)
 const [friction,hands,angle]=group.querySelectorAll('select')
 return {
  show(visible){group.style.display=visible?'flex':'none'},
  lock(state){for(const input of group.children)input.disabled=state},
  values(){return {mu:+friction.value,grip:+hands.value,slope:+angle.value*Math.PI/180}}
 }
}

export function contactReadout(root,jump){
 const node=document.createElement('div')
 node.style.cssText='white-space:pre-line;margin:6px 0;border-top:1px solid var(--divider);padding-top:6px'
 node.innerHTML=`<strong>相对上背 · 前方为正</strong>
<div></div><div class="row" style="flex-wrap:wrap;gap:6px"><button type="button">最大滚转</button><button type="button">最大滑移</button></div>
<details><summary>杠轴力矩与接触力</summary><div></div></details>`
 root.append(node)
 const [now,,forces]=node.querySelectorAll('div'),[roll,slip]=node.querySelectorAll('button')
 const fmt=(x,n=2)=>Math.abs(x)<.5*10**-n?(0).toFixed(n):x.toFixed(n)
 function show(rows){
  const start=rows[0].rack
  node.hidden=!start
  if(!start)return
  for(const [key,button,scale,unit,label] of [['roll',roll,180/Math.PI,'°','最大滚转'],['slip',slip,1000,' mm','最大滑移']]){
   const value=i=>Math.abs(rows[i].rack[key]-start[key])*scale
   const j=rows.reduce((best,_,i)=>value(i)>value(best)?i:best,0)
   button.textContent=label+' '+(key==='slip'&&value(j)<.05?'＜0.05':fmt(value(j)))+unit
   button.onclick=()=>jump(j/(rows.length-1))
  }
 }
 function update(b,a){
  if(!b)return
  const mm=k=>(b[k]-a[k])*1000
  const slide=mm('slip')
  now.textContent='沿背 '+fmt(mm('travel'))+' mm　滚转 '+fmt((b.roll-a.roll)*180/Math.PI)+'°\n滑移 '+(Math.abs(slide)<.05?'＜0.05':fmt(slide))+' mm　切向力占摩擦上限 '+fmt(100*b.ratio,1)+'%\n单手稳杠力 '+fmt(Math.hypot(b.hn,b.ht),1)+' N　单手力矩 '+fmt(b.torque,3)+' N·m'
  forces.textContent='上背法向力 '+fmt(b.normal,1)+' N　切向力 '+fmt(b.tangent,1)+' N\n杠轴力矩分解（N·m）\n摩擦 '+fmt(b.frictionMoment,4)+'　滚阻 '+fmt(b.rollingMoment,4)+'\n双手 '+fmt(2*b.torque,4)+'　套筒 '+fmt(b.bearingMoment,4)+'\n净力矩 '+fmt(b.net,4)+'\n滑移按沿背位移减去滚动弧长估计，显示相对起始帧的净变化。低于 0.05 mm 时不区分软接触微滑和数值漂移。'
 }
 return {show,update}
}
