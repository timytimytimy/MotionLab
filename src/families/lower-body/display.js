import {groups as muscles} from './recruit.js'
const metrics=[['knee','膝外力矩'],['hip','髋外力矩'],['ankle','踝外力矩'],['kneeAngle','屈膝角','°'],['hipAngle','屈髋角','°'],['shinAngle','小腿前倾','°'],['pitch','躯干前倾','°'],['height','杠心高度',' cm'],['left','左脚分担','%']].map(([id,label,unit=' N·m'])=>{
 const get=(m,s)=>m[id]??m[s][id]
 return {id,label,unit,read:(frame,side='l')=>get(frame.metrics,side),curve:(p,t,model,side='l',opts)=>get(model.measure(p,t,opts),side)}
})
// Fast geometry is used while dragging. Display frames carry the same
// contact points under support, without requiring the render skeleton.
export function lowerAnchor(frame,name,side){
  const [x,y,z]=name==='bar'?(frame.equipment?.bar.position??frame.bar.toArray()):
    (frame.support??frame.loads)[side].points[name]
  return {x,y,z}
}
export function lowerBodyDisplay(strategyNote,parts){
 return {
  inspector:{regions:[
    {label:'髋关节 · 臀部',keys:['glute','med','minimus','flexors','tfl','piri'],preview:2},
    {label:'大腿 · 膝关节',keys:['quad','ham','add','adductors','grac','sart'],preview:2},
    {label:'小腿 · 踝足',keys:['calf','sole','anterior','post','fib','ext','toeFlex'],preview:1},
    {label:'背部',keys:[],note:'张力未建模'}
  ]},
  parts,anchor:lowerAnchor,
  instant:frame=>['hip','knee','ankle'].map((key,i)=>['髋','膝','踝'][i]+' '+frame.metrics.l[key].toFixed(1)).join('　')+' N·m · 左侧',
  forcePerBundle:1100,
  layout:'lower-body',strategyNote,
  groups:[{id:'pose',label:'动作策略'},{id:'feet',label:'双脚位置'},{id:'load',label:'杠铃与平衡'}],
  cameras:[{id:'iso',label:'立体',icon:'box',pose:[37,8,2.08,.82,.02]},
    {id:'side',label:'侧面',hint:'隐藏杠铃片，展示关节和当前力臂',pose:[90,0,1.98,.83,0]},
    {id:'front',label:'正面',pose:[0,0,2.15,.82,0]},
    {id:'back',label:'背面',pose:[180,0,2.15,.82,0]}],
  metrics,muscles,customChart:true,customMetrics:true,bilateralMetrics:true,minWidth:2.55

 }
}
