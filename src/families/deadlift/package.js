import {pull as taskDefinition} from '../../tasks/lifts.js'
import {columnPanel} from './column-panel.js'
import {discMetrics,discPanel} from './disc-panel.js'
import {readExtra,upper} from './upper.js'
import {defineMotion} from '../../core/motion.js'
import {lowerBodyDisplay} from '../lower-body/display.js'
import {createPullModel} from './model.js'
import {duration,lockout} from './geometry.js'

import {liftoff} from './balance.js'
export function definePull({id,name,icon,order,majorMuscles,normal,ranges,presets}){
 const field=(group,key,label,unit,hint)=>{
  const [min,max]=ranges[key]
  return {group,key,label,unit,min,max,hint,step:1,scope:'global'}
 }
 const fields=[
  field('pose','hip','起拉髋高',' cm','预紧开始时髋关节中心距地面的高度'),
  {key:'preRise',group:'pose',scope:'global',label:'预紧抬髋',unit:' cm',min:0,max:4,step:1,hint:'预紧阶段在初始位置基础上抬高髋部，离地前杠高不变。'},
  {key:'inward',group:'pose',scope:'global',label:'起拉膝内收',unit:'°',min:0,max:15,step:1,hint:'绕髋踝轴旋转的目标值，受杠铃间隙限制，随伸膝减小。'},
  {key:'posteriorTilt',group:'pose',scope:'global',label:'起拉骨盆后倾',unit:'°',min:0,max:12,step:1,hint:'相对其余设置相同的起拉姿态。腰屈合计上限 24°，达到上限时以实际后倾角为准。'},
  {key:'lumbar',group:'pose',scope:'global',label:'腰椎屈曲',unit:'°',min:0,max:24,step:1,hint:'相对中立参考的额外屈曲，起拉时最大，锁定时归零。'},
  {key:'thoracic',group:'pose',scope:'global',label:'胸椎屈曲',unit:'°',min:0,max:18,step:1,hint:'独立调整胸椎，保持手杠接触，锁定时归零。'},
  {key:'track',label:'起拉轨迹',group:'pose',scope:'global',options:[{label:'合重心稳定',value:'steady'},{label:'原轨迹',value:'original'}]},
  {key:'kneeStart',label:'起拉膝前移',unit:' mm',group:'pose',scope:'global',min:40,max:85,step:5,hint:'稳定模式下膝中心在踝前方的距离，侧移前取值。'},
  field('pose','distance','起拉杠距',' cm','杠心在双踝中点前方的水平距离'),
  field('feet','stance','站距',' cm','双踝中心之间的距离'),
  field('feet','toe','脚尖外展','°','两脚分别向外旋转的角度'),
  field('load','grip','握距',' cm','两手握点间距，双正握'),
  field('load','shift','起拉横移',' cm','杠铃和骨盆的横移量，锁定时回到中心')
 ]
 const choices={...presets,custom:{name:'自定义方案',hint:'拖动滑块查看联动，可保存当前姿势为对比基准。'}}
 function validate({parameters:p}){
  p={preRise:0,inward:0,posteriorTilt:0,lumbar:0,thoracic:0,track:'original',kneeStart:normal.kneeStart,...p}
  const clean={}
  for(const {key,label,min,max} of fields){
   const n=p?.[key]
   if(key==='track'){
    if(n!=='steady'&&n!=='original')throw Error('无效轨迹')
    clean[key]=n
    continue
   }
   if(!Number.isInteger(n)||n<min||n>max)throw Error(name+'参数无效 · '+label)
   clean[key]=n
  }
  return clean
 }
 const display=lowerBodyDisplay('前 0.16 秒逐步拉紧，杠片离地后由双脚支撑人体与杠铃。伸膝为正，屈膝为负。',{
   hip:{name:'髋部',keys:['hip','shift']},ankle:{name:'脚位',keys:['stance','toe']},
   bar:{name:'杠铃',single:true,hidden:v=>!v.bar,keys:['distance','grip']}
 })
 display.metrics=[...display.metrics].sort((a,b)=>Number(b.id==='hip')-Number(a.id==='hip'))
 display.metrics.push({id:'posteriorTilt',label:'骨盆额外后倾',single:true,unit:'°',read:f=>f.metrics.posteriorTilt,
  curve:(p,t,model,side,opts)=>model.measure(p,t,opts).posteriorTilt})
 display.pull=true
 display.columnPanel=columnPanel
 display.discMetrics=discMetrics
 display.discPanel=discPanel
 display.metrics.push(...[['systemZ','人杠合重心距踝'],['barZ','杠心距踝']].map(([id,label])=>({
  id,label,unit:' cm',read:frame=>frame.metrics[id],curve:(p,t,model,side,opts)=>model.measure(p,t,opts)[id]
 })))
 for(const [id,label,unit] of [['kneeExtension','伸膝净需求',' N·m'],['hipAdduction','髋内收净需求',' N·m'],
  ['hipAxial','髋轴向外力矩',' N·m'],['kneeFrontal','膝额面外力矩',' N·m'],
  ['kneeAxial','膝轴向外力矩',' N·m'],['ankleRoll','踝侧倾外力矩',' N·m'],
  ['spread','髋外展角','°'],['ankleAngle','踝背屈角','°']]){
  display.metrics.push({id,label,unit,read:(frame,side)=>frame.metrics[side][id],
   curve:(p,t,model,side,opts)=>model.measure(p,t,opts)[side][id]})
 }
 display.upper=upper
 display.muscles=[...display.muscles,...upper]
 const [hip,thigh,calf]=display.inspector.regions
 const region=(label,...parts)=>({label,keys:parts.flat().map(g=>g.id)})
 display.inspector.regions=[hip,thigh,region('躯干 · 腰腹',upper.slice(0,5),upper.slice(28,30)),
  region('肩胛 · 上背',upper.slice(5,12)),region('肩部 · 肩袖',upper.slice(12,20)),
  region('上臂 · 胸部',upper.slice(20,28),upper.slice(30,33)),region('前臂 · 腕部',upper.slice(33)),calf]
  .map((r,i)=>({...r,expanded:i<3,preview:0}))
 return defineMotion({
  task:taskDefinition,
  apiVersion:1,readExtra,id,name,version:'motionlab.'+id+'/1',duration,start:liftoff,
  navigation:{icon,order},majorMuscles,display,fields,
  phases:[{name:'预紧',end:liftoff,target:0},{name:'起拉',end:.22,target:liftoff,keyframe:true},{name:'伸髋',end:lockout,target:.31},
   {name:'锁定',end:1-lockout,target:.5,keyframe:true},{name:'下放',end:1,target:.77}],
  initial:'standard',menu:[{ids:Object.keys(choices)}],presets:choices,
  makePreset(key,custom){
   return validate({parameters:key==='custom'&&custom?custom:{...normal,...choices[key].set}})
  },
  createModel:source=>createPullModel(id,source),validate
 })
}
