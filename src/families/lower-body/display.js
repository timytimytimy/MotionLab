const muscles=[
 {id:'quad',label:'股四头肌',color:'#f1473b',meshes:['rectus_femoris','vastus_lateralis','vastus_intermedius','vastus_medialis']},
 {id:'glute',label:'臀大肌',color:'#f96042',meshes:['gluteus_maximus']},
 {id:'calf',label:'小腿后群',color:'#ff9961',meshes:['soleus','gastrocnemius_medial','gastrocnemius_lateral']}
]
const metrics=[['knee','膝外力矩'],['hip','髋外力矩'],['ankle','踝外力矩'],['kneeAngle','屈膝角','°'],['hipAngle','屈髋角','°'],['shinAngle','小腿前倾','°'],['pitch','躯干前倾','°'],['height','杠心高度',' cm'],['left','左脚分担','%']].map(([id,label,unit=' N·m'])=>{
 const get=(m,s)=>m[id]??m[s][id]
 return {id,label,unit,read:(frame,side='l')=>get(frame.metrics,side),curve:(p,t,model,side='l')=>get(model.measure(p,t),side)}
})
export function lowerBodyDisplay(strategyNote){
 return {
  layout:'lower-body',strategyNote,
  groups:[{id:'pose',label:'动作策略'},{id:'feet',label:'双脚位置'},{id:'load',label:'杠铃与平衡'}],
  cameras:[{id:'iso',label:'立体',icon:'box',pose:[37,8,2.08,.82,.02]},
    {id:'side',label:'侧面',hint:'隐藏杠铃片，展示关节和当前力臂',pose:[90,0,1.98,.83,0]},
    {id:'front',label:'正面',pose:[0,0,2.15,.82,0]},
    {id:'back',label:'背面',pose:[180,0,2.15,.82,0]}],
  metrics,muscles,customChart:true,customMetrics:true,bilateralMetrics:true,minWidth:2.55

 }
}
