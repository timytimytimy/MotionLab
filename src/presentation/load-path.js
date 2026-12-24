export function loadPanel(anchor){
 const box=document.createElement('details')
 box.style.cssText='font-size:12px;line-height:1.75;padding:8px 0;font-variant-numeric:tabular-nums'
 box.innerHTML='<summary>全身受力 · 左右对照</summary><div></div><small>准静态外力合量 N / 力矩大小 N·m，含分段自重。肩带为同一载荷在不同参考点的力矩，脊柱按骨架分区。不能当作肌肉张力或关节接触压力。</small>'
 anchor.after(box)
 const body=box.querySelector('div')
 let latest
 function paint(){
  const a=latest
  if(!a?.rows){body.textContent=a?.unavailable??'当前模式缺少静态支撑数据';return}
  const cell=k=>a.rows[k].force.toFixed(0)+' / '+a.rows[k].moment.toFixed(1)
  const limbs={thigh:'髋',shin:'膝',foot:'踝',clavicle:'锁骨',scapula:'肩胛',upper_arm:'肩',forearm:'肘',hand:'腕'}
  const spine={neck_01:'颈部',spine_05:'上胸',spine_04:'中胸',spine_03:'胸腰',spine_02:'上腰',spine_01:'下腰'}
  body.innerHTML='<table style="width:100%;text-align:right;font:inherit"><tr><th>部位</th><th>左</th><th>右</th></tr>'+
   Object.entries(limbs).map(([k,n])=>'<tr><td>'+n+'</td><td>'+cell(k+'_l')+'</td><td>'+cell(k+'_r')+'</td></tr>').join('')+
   Object.entries(spine).map(([k,n])=>'<tr><td>'+n+'</td><td colspan="2">'+cell(k)+'</td></tr>').join('')+
   '</table>'+(a.residual.balanced?'全身外力与力矩闭合':'支撑未闭合，仅供排查')
 }
 box.ontoggle=paint
 return frame=>{latest=frame.simulation.loadPath;if(box.open)paint()}
}
