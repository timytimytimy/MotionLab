import {squat as taskDefinition} from '../../tasks/lifts.js'
import {mountFree} from './free-panel.js'
import {mountCoupling,validateCoupling} from './coupled-panel.js'
import {perturb} from './perturb.js'
import {upper,regions} from './upper.js'
import {readExtra as legs} from '../../families/lower-body/recruit.js'
import {lowerBodyDisplay} from '../../families/lower-body/display.js'
import {defineMotion} from '../../core/motion.js'
import {createModel} from './model.js'
import {duration} from './geometry.js'

export function readExtra(doc){
 const {pressure=12,hand=0}=doc.recruitment??{}
 if(![6,12].includes(pressure)||![0,-24.525,5,24.525].includes(hand))throw Error('上身实验参数无效')
 if(doc.recruitment?.coupling)return {...legs(doc),pressure,hand,coupling:validateCoupling(doc.recruitment.coupling)}
 return doc.recruitment?.pressure===undefined&&doc.recruitment?.hand===undefined?legs(doc):{...legs(doc),pressure,hand}
}
const normal={rack:'high',stance:40,toe:20,depth:96,shin:36,balance:4,shift:0,grip:76}
const presets={
 high:{name:'高杠深蹲',hint:'双脚对称，杠心落在踝前 4 cm。默认以本预设为基准，虚线随所选基准变化。'},
 low:{name:'低杠深蹲',hint:'杠位降低，膝前移减少。切到侧面观察躯干前倾。',set:{rack:'low',shin:29,grip:82}},
 wide:{name:'宽站距深蹲',hint:'双踝相距 56 cm，脚尖外展 32°。从正面观察膝盖轨迹。',set:{stance:56,toe:32,shin:31}},
 half:{name:'半蹲',hint:'缩短下蹲幅度，比较髋膝活动范围。',set:{depth:60,shin:28}},
 forward:{name:'膝前移增加',hint:'保持高杠和站距，增加小腿前倾。',set:{shin:43}},
 left:{name:'重心左移',hint:'下降时骨盆与杠铃向左移动，观察两脚分担的变化。',set:{shift:5}},
 custom:{name:'自定义方案',hint:'修改参数可实时查看联动，可保存当前姿势为对比基准。'}
}
const range=(group,key,label,unit,min,max,hint)=>({group,key,label,unit,min,max,hint,step:1,scope:'global'})
const fields=[
 {group:'pose',key:'rack',label:'杠位',scope:'global',options:[{label:'高杠',value:'high'},{label:'低杠',value:'low'}]},
 range('pose','depth','下蹲深度','°',45,105,'底部大腿相对向下竖线的侧面投影角，90° 为水平'),
 range('pose','shin','小腿前倾目标','°',24,44,'底部沿脚尖方向的前移量由该目标角控制'),
 range('pose','inward','双膝内移旋转','°',0,18,'膝绕同侧髋踝连线向内旋转，底部最大，并非临床膝外翻角'),
 range('pose','cave','起身膝内收','°',0,15,'起身前段膝绕髋踝轴向内旋转，随后还原'),
 range('pose','rise','起身收胫','°',0,12,'起身前段小腿提前回正，观察髋与肩的上升差'),
 range('pose','wink','骨盆眨眼 · 额外腰屈','°',0,20,'下降末段逐渐增加的腰椎屈曲角，底部最大。骨盆后倾幅度由杠位约束求出'),
 range('pose','extend','脊柱偏伸展','%',0,100,'底部向偏伸展参考曲度过渡，百分比表示姿态插值'),
 range('feet','stance','站距',' cm',26,60,'两侧踝关节中心的距离'),
 range('feet','toe','脚尖外展','°',0,40,'双足相对正前方的外展角度'),
 range('load','shift','底部横移',' cm',-6,6,'正值向人体左侧，负值向右侧'),
 range('load','balance','底部杠心距踝前方',' cm',0,8,'侧面看杠铃轴线相对双踝的水平距离'),
 range('load','grip','握距',' cm',60,98,'双手掌心之间的距离')
]
function validate({parameters:p}){
 const result={}
 for(const f of fields){
  const extra=['inward','rise','extend','cave','wink'].includes(f.key)
  const n=extra&&p?.[f.key]===undefined?0:p?.[f.key]
  if(f.options?!f.options.some(x=>x.value===n):!Number.isInteger(n)||n<f.min||n>f.max)throw Error('深蹲参数无效 · '+f.label)
  result[f.key]=n
 }
 return result
}
const [hip,thigh,calf]=lowerBodyDisplay('',{}).inspector.regions
const [trunk,...shoulders]=regions
const squatRegions=[hip,thigh,trunk,calf,...shoulders].map((r,i)=>({...r,preview:0,expanded:i<3}))
export default defineMotion({
 majorMuscles:[
  'gluteus_maximus','gluteus_medius','rectus_femoris','biceps_femoris_long',
  'adductor_magnus','erector_spinae','transversus_abdominis','rectus_abdominis',
  'internal_oblique','external_oblique','soleus','gastrocnemius_medial'
 ],
  task:taskDefinition,
  navigation:{icon:'squat',order:2},
 apiVersion:1,readExtra,id:'squat',name:'杠铃深蹲',version:'motionlab.squat/1',duration,start:.5,
 phases:[{name:'下蹲',end:.46,target:.24},{name:'底部',end:.54,target:.5,keyframe:true},{name:'起身',end:1,target:.77}],
 display:{...lowerBodyDisplay('大腿与地面平行时，深度为 90°。',{
     hip:{name:'髋部',keys:['depth','shift']},knee:{name:'膝部',keys:['shin']},
     ankle:{name:'脚位',keys:['stance','toe']},bar:{name:'杠铃',single:true,hidden:v=>!v.bar,keys:['balance','grip']}
   }),
   mountFree,mountCoupling,defaultCoupling:validateCoupling({}),perturb,upper,muscles:[...lowerBodyDisplay('',{}).muscles,...upper],inspector:{regions:squatRegions},
   quick:['depth','shin','stance','toe','shift','balance','rack','grip'].map(key=>({key}))},
 fields,initial:'high',menu:[{ids:Object.keys(presets)}],presets,
 makePreset(key,custom){
  return validate({parameters:key==='custom'&&custom?custom:{...normal,...presets[key].set}})
 },
 createModel,validate
})
