import {defineMotion} from '../../core/motion.js'
import {createModel} from './model.js'
import {duration} from './geometry.js'

const normal={rack:'high',stance:40,toe:20,depth:96,shin:36,balance:4,shift:0,grip:76}
const presets={
 high:{name:'高杠深蹲',hint:'双脚对称，杠心落在踝前 4 cm。曲线虚线始终为本预设。'},
 low:{name:'低杠深蹲',hint:'杠位降低，膝前移减少。切到侧面观察躯干前倾。',set:{rack:'low',shin:29,grip:82}},
 wide:{name:'宽站距深蹲',hint:'双踝相距 56 cm，脚尖外展 32°。从正面观察膝盖轨迹。',set:{stance:56,toe:32,shin:31}},
 half:{name:'半蹲',hint:'缩短下蹲幅度，比较髋膝活动范围。',set:{depth:60,shin:28}},
 forward:{name:'膝前移增加',hint:'保持高杠和站距，增加小腿前倾。',set:{shin:43}},
 left:{name:'重心左移',hint:'下降时骨盆与杠铃向左移动，观察两脚分担的变化。',set:{shift:5}},
 custom:{name:'自定义方案',hint:'修改参数可实时查看联动，按 B 临时切换到高杠基准。'}
}
const range=(group,key,label,unit,min,max,hint)=>({group,key,label,unit,min,max,hint,step:1,scope:'global'})
const fields=[
 {group:'pose',key:'rack',label:'杠位',scope:'global',options:[{label:'高杠',value:'high'},{label:'低杠',value:'low'}]},
 range('pose','depth','下蹲深度','°',45,105,'底部大腿相对向下竖线的侧面投影角，90° 为水平'),
 range('pose','shin','小腿前倾目标','°',24,44,'底部沿脚尖方向的前移量由该目标角控制'),
 range('feet','stance','站距',' cm',26,60,'两侧踝关节中心的距离'),
 range('feet','toe','脚尖外展','°',0,40,'双足相对正前方的外展角度'),
 range('load','shift','底部横移',' cm',-6,6,'正值向人体左侧，负值向右侧'),
 range('load','balance','底部杠心距踝前方',' cm',0,8,'侧面看杠铃轴线相对双踝的水平距离'),
 range('load','grip','握距',' cm',60,98,'双手掌心之间的距离')
]
function validate({parameters:p}){
 const result={}
 for(const f of fields){
  const n=p?.[f.key]
  if(f.options?!f.options.some(x=>x.value===n):!Number.isInteger(n)||n<f.min||n>f.max)throw Error('深蹲参数无效 · '+f.label)
  result[f.key]=n
 }
 return result
}
const muscles=[
 {id:'quad',label:'股四头肌',color:'#f1473b',meshes:['rectus_femoris','vastus_lateralis','vastus_intermedius','vastus_medialis']},
 {id:'glute',label:'臀大肌',color:'#f96042',meshes:['gluteus_maximus']},
 {id:'calf',label:'小腿后群',color:'#ff9961',meshes:['soleus','gastrocnemius_medial','gastrocnemius_lateral']}
]
const metrics=[['knee','膝外力矩'],['hip','髋外力矩'],['ankle','踝外力矩'],['kneeAngle','屈膝角','°'],['hipAngle','屈髋角','°'],['shinAngle','小腿前倾','°'],['pitch','躯干前倾','°'],['height','杠心高度',' cm'],['left','左脚分担','%']].map(([id,label,unit=' N·m'])=>{
 const get=(m,s)=>m[id]??m[s][id]
 return {id,label,unit,read:(frame,side='l')=>get(frame.metrics,side),curve:(p,t,model,side='l')=>get(model.measure(p,t),side)}
})
export default defineMotion({
  navigation:{icon:'squat',order:2},
 apiVersion:1,id:'squat',name:'杠铃深蹲',version:'motionlab.squat/1',duration,start:.5,
 phases:[{name:'下蹲',end:.46,target:.24},{name:'底部',end:.54,target:.5,keyframe:true},{name:'起身',end:1,target:.77}],
 display:{
  groups:[{id:'pose',label:'动作策略'},{id:'feet',label:'双脚位置'},{id:'load',label:'杠铃与平衡'}],
  cameras:[{id:'iso',label:'立体',icon:'box',pose:[37,8,2.08,.82,.02]},
    {id:'side',label:'侧面',hint:'隐藏杠铃片，展示关节和当前力臂',pose:[90,0,1.98,.83,0]},
    {id:'front',label:'正面',pose:[0,0,2.15,.82,0]},
    {id:'back',label:'背面',pose:[180,0,2.15,.82,0]}],
  metrics,muscles,customChart:true,customMetrics:true,bilateralMetrics:true,minWidth:2.55
 },
 fields,initial:'high',menu:[{ids:Object.keys(presets)}],presets,
 makePreset(key,custom){
  return validate({parameters:key==='custom'&&custom?custom:{...normal,...presets[key].set}})
 },
 createModel,validate
})
