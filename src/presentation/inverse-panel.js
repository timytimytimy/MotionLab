const fixed=(v,n=1)=>Number.isFinite(v)?v.toFixed(n):'—'
const axes=v=>v.map(x=>fixed(x)).join(' / ')
const names={thigh:'髋',shin:'膝',foot:'踝',upper_arm:'肩',forearm:'肘',hand:'腕',scapula:'肩胛参考点',clavicle:'锁骨参考点',
 spine_01:'下腰',spine_02:'上腰',spine_03:'胸腰',spine_04:'中胸',spine_05:'上胸',neck_01:'颈部'}
export function inversePanel(anchor){
 const box=document.createElement('details')
 box.className='idPanel'
 box.style.cssText='font-size:12px;line-height:1.7;margin:8px 0;padding:9px;border:1px solid var(--divider);border-radius:10px;font-variant-numeric:tabular-nums'
 box.innerHTML=`<summary style="cursor:pointer"><strong>三维逆动力学</strong>　<span style="color:var(--warm)"></span></summary>
 <div class="idBody">
 <div class="idContact" style="white-space:pre-line;margin:7px 0"></div>
 <div style="display:flex;justify-content:space-between;align-items:center">
 <select aria-label="逆动力学部位">${Object.entries(names).map(([id,n])=>'<option value="'+id+'">'+n+'</option>').join('')}</select>
 <select aria-label="逆动力学侧别"><option value="l">左侧</option><option value="r">右侧</option></select></div>
 <div class="idJoint" style="white-space:pre-line;margin-top:8px"></div>
 <small>分量顺序 X 向左 / Y 向上 / Z 向前（卧推向脚）。净力矩作用于远端或上方自由体。肩胛与锁骨为载荷参考点。支撑分配按接触约束估计，卧推未指定主动蹬腿。</small>
 <details><summary>计算范围与验证</summary>按动作时间对相邻姿态作 ±80 ms 差分，播放倍速只影响观看。四肢、躯干和杠铃计入平动与转动，杠铃保持水平。全身动态联动使用此载荷计算募集和反力。常规静载表仍独立计算。净力不能当作关节面压力。仅徒手深蹲的总地面反力做过实测对照。</details>
 </div>`
 anchor.before(box)
 const [which,side]=box.querySelectorAll('select')
 const headline=box.querySelector('span'),details=box.querySelector('.idBody')
 const contact=box.querySelector('.idContact'),joint=box.querySelector('.idJoint')
 let data
 function update(){
  if(!box.open||!data?.rows)return
  const {aggregate,contacts,grip,plate,needs,rows}=data
  const y=(a,key)=>a.filter(c=>c.id.startsWith(key)).reduce((s,c)=>s+c.forceN[1],0)
  const bench=contacts.some(c=>c.id.startsWith('back'))
  const bar=needs.at(-1)
  contact.textContent=[
    '人体支撑合力 N　'+axes(aggregate.forceN),
    '左脚 '+fixed(y(contacts,'foot-l'))+' N　右脚 '+fixed(y(contacts,'foot-r'))+' N ↑',
    ...(bench?['凳面支撑　头 '+fixed(y(contacts,'head'))+' N　背 '+fixed(y(contacts,'back'))+' N　臀 '+fixed(y(contacts,'pelvis'))+' N']:[]),
    '杠铃所需合力 N　'+axes(bar.forceN),
    '左手 '+fixed(y(grip.contacts,'hand-l'))+' N　右手 '+fixed(y(grip.contacts,'hand-r'))+' N ↑',
    ...(plate.forceN[1]>0?['地面承杠 '+fixed(plate.forceN[1])+' N']:[]),
    ...(y(grip.contacts,'back')?['杠背接触 '+fixed(y(grip.contacts,'back'))+' N']:[])
   ].join('\n')
  const key=which.value
  side.hidden=!!rows[key]
  const r=rows[key]??rows[key+'_'+side.value]
  joint.textContent=['净力 N　'+axes(r.forceN),'净力矩 N·m　'+axes(r.momentNm),
   '力矩大小 '+fixed(r.moment)+' N·m',...(key==='shin'?['沿膝轴伸膝 '+fixed(r.extensionNm)+' N·m']:[])].join('\n')
 }
 which.onchange=side.onchange=box.ontoggle=update
 return frame=>{
  data=frame.simulation.inverse
  details.hidden=!data?.rows
  headline.textContent=data?.error??(data?'支撑 ↑ '+fixed(data.aggregate.forceN[1],0)+' N':'当前独立回放未接入')
  update()
 }
}
