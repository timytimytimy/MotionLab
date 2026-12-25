import {parts,anchor} from './drag.js'
import {jointNames} from './moments.js'

export const display={
  groups:[
    {id:'arm',label:'肩胛控制'}, {id:'wrist',label:'腕角'},
    {id:'bar',label:'杠铃设置'}, {id:'more',label:'手臂姿态与底部高度'}
  ],
  inspector:{example:{label:'肩胛示例',hint:'100 kg · 固定肩胛 0° · 推起 82%'}},
  fit:'width',
  cameras:[
    {id:'iso',minSpan:1.06,label:'立体',icon:'box',pose:[-155,40,2.13,.204,.21]},
    {id:'side',label:'侧面',hint:'观察腕背伸角，暂时隐藏挡住手腕的杠铃片',pose:[-90,0,1.94,.285,.23]},
    {id:'head',minSpan:1,label:'头侧',hint:'正对杠铃，观察腕肘对齐和力环间距',pose:[180,0,2.65,.24,.17]},
    {id:'girdle',label:'肩带',hint:'近看青绿色锁骨和橙色肩胛骨，临时切到骨骼图层',pose:[180,33,.77,.11,-.025]},
    {id:'above',label:'俯视',pose:[-90,90,3.65,.125,.32]},
    {id:'back',label:'凳下',hint:'从下方查看中斜方肌和菱形肌',pose:[180,-90,.88,.1,.035]}
  ],
  objects:[
    {id:'bench',label:'卧推凳',visible:true}, {id:'bar',label:'杠铃',visible:true},
    {id:'path',label:'杠铃轨迹'}, {id:'elbow',label:'肘部轨迹'},
    {id:'alignment',label:'头侧与侧面对齐线',visible:true}
  ],
  parts,anchor,
  instant:(frame,vis)=>(vis.arm==='l'?'左':'右')+'侧 · '+
    Object.entries(jointNames).map(([key,name])=>name+' '+frame.moments[vis.arm][key].toFixed(1)).join('　')+' N·m',
  quick:[
    {key:'retract',label:'肩胛后缩',min:-10,max:10,aria:'双侧固定后缩角度',
      read:(p,pose,s)=>pose[s].retract,set:(arm,v)=>{arm.retract=v;arm.travel=0},
      kind:p=>p.l.travel||p.r.travel?'动态':'双侧固定'},
    {key:'grip'},{key:'flare'},{key:'palm',max:35},{key:'touch'},{key:'stop'},{key:'travel'}
  ],
  customChart:true,
  bilateralMetrics:true,
  metrics:[
    ['retract','后缩目标'],['up','上回旋目标'],['lift','上提目标'],
    ['abduction','肩外展（俯视）'],['inner','肘内角'],['flex','肘屈曲'],
    ['extension','腕背伸（侧面）'],['tilt','前臂偏离垂直'],['frontTilt','头侧偏角（外为正）']
  ].map(([id,label])=>({id,label,unit:'°',read:(frame,side)=>frame[side][id]})).concat(
    [['clavicleElevation','锁骨抬高 Δ'],['clavicleProtraction','锁骨前伸 Δ']]
      .map(([id,label])=>({id,label,unit:'°',read:(frame,side)=>frame[side].girdle[id]}))
  ),
}
