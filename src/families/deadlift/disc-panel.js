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
 <div class="note"></div>
 <small>力用 N，力矩用 N·m。下行是相对基准的差值，点数值看曲线。剪切向前为正。被动张力为相对中立位的等效增量。四个截面均为准静态估算，不能判断损伤风险。</small>`
 $('#stackLab').after(box)
 box.querySelector('button').onclick=()=>{pause();jump(motion.start)}
 const sync=['lumbar','thoracic'].map(key=>{
  const src=$('#'+key)
  const row=document.createElement('label')
  row.style.cssText='display:flex;align-items:center;gap:10px;margin:6px 0'
  const title=key==='lumbar'?'腰椎屈曲':'胸椎屈曲'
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
 return (p,a,b,current)=>{
  sync.forEach(fn=>fn(p))
  updates.forEach(fn=>fn(a,b,current))
  box.querySelector('.now').textContent='当前腰屈 '+a.lumbarDeg.toFixed(1)+'° · 胸屈 '+a.thoracicDeg.toFixed(1)+'° · 锁定归零'
  box.querySelector('.note').textContent=[a.limitedArm?'肩部力臂取采样边界':'',a.limitedBack?'背部力臂取采样边界':''].filter(Boolean).join(' · ')
 }
}
