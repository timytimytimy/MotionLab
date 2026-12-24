import trials from './trials.json' with {type:'json'}
export function perturb(el){
 const box=document.createElement('details')
 box.innerHTML=`<summary style="cursor:pointer">底部扰动实验 · 独立回放</summary>
 <div>固定 100 kg · 初压 12 kPa · 同一回正辅助</div>
 <div class="row"><select aria-label="底部预设"><option value="high">高杠</option><option value="low">低杠</option></select>
 <select aria-label="腹压响应"><option value="100">压缩升压</option><option value="0">恒压</option></select>
 <select aria-label="后方肌群驱动"><option value="0.2">背肌降 20%</option><option value="0">持续预紧</option></select></div>
 <div>腰椎相对前屈 °　实线 加扰动　虚线 无扰动</div>
 <svg viewBox="0 0 310 96" style="width:100%;display:block" aria-label="1.6 秒内的前屈变化"></svg>
 <input type="range" min="0" max="160" value="40" aria-label="实验时间" style="width:100%"><div class="labRead"></div>
 <small>100–200 ms 施加前屈扰动，峰值 15 N·m。背肌降幅在 100–350 ms 保持。此处显示双侧合力标量和，独立于主动画。</small>`
 el.append(box)
 const svg=box.querySelector('svg'),slider=box.querySelector('input')
 function update(){
  const key=[...box.querySelectorAll('select')].map(e=>e.value).join('/')
  const a=trials[key+'/15'],b=trials[key+'/0'],i=+slider.value
  const peak=Math.max(...a.map(v=>v[0])),x=j=>30+1.7*j,y=v=>80-v*30
  const curve=data=>data.map(([v],j)=>(j?'L':'M')+x(j)+' '+y(v)).join(' ')
  svg.innerHTML=`<g font-size="10" fill="currentColor">${[0,1,2].map(n=>'<text x="8" y="'+(y(n)+3)+'">'+n+'</text><path stroke="currentColor" opacity=".18" d="M30 '+y(n)+'H302"/>').join('')}<text x="28" y="94">0</text><text x="274" y="94">1.6 s</text></g><g stroke="currentColor" fill="none"><path stroke-width="2" d="${curve(a)}"/><path stroke-dasharray="4 3" d="${curve(b)}"/><path opacity=".6" d="M${x(i)} 5V80"/></g><circle fill="currentColor" cx="${x(i)}" cy="${y(a[i][0])}" r="3"/>`
  const [deg,p,m,l,h]=a[i]
  box.querySelector('.labRead').innerText=`${i*10} ms · 前屈 ${deg.toFixed(3)}° · 峰值 ${peak.toFixed(3)}°\n无扰动 ${b[i][0].toFixed(3)}° · 同刻差 ${(deg-b[i][0]).toFixed(3)}°\n腹压 ${p.toFixed(2)} kPa · 多裂肌 ${Math.round(m)} N\n最长肌 ${Math.round(l)} N · 髂肋肌 ${Math.round(h)} N`
 }
 box.oninput=update;update()
}
