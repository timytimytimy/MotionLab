import {bench as taskDefinition} from '../../tasks/lifts.js'
import {display} from './display.js'
import {readStrength,strengthForRatio} from './capacity.js'
import { defineMotion } from '../../core/motion.js'
import { createModel, duration } from './model.js'
import { ranges, version, legacyVersion, validate } from './solver.js'
import { presets, makePreset } from './presets.js'
import { readMass, moments, sampleCycle } from './moments.js'
import optimum from './optimum.json' with { type:'json' }

const fields = [
  ['arm', 'retract', '底部后缩', '负值为前伸，正值为后缩'],
  [
    'arm',
    'travel',
    '后缩变化幅度',
    '从顶端到底部增加的后缩角度，设为零可固定肩胛',
  ],
  ['arm', 'up', '肩胛上回旋', '控制肩胛朝向，负值为下回旋'],
  ['arm', 'lift', '肩胛上提', '基础上提量，负值为下沉'],
  ['arm', 'shrug', '推起额外上提', '推起时临时增加的上提角，3.12 秒达到峰值'],
  [
    'more',
    'flare',
    '开肘偏好',
    '肘部引导方向与躯干长轴的夹角，实际角度由握杠约束决定',
  ],
  ['wrist', 'palm', '腕背伸', '以前臂为基准，0° 为侧面投影中手背与前臂对齐'],
  ['bar', 'grip', '掌心握距', '两个掌心锚点的间距'],
  ['bar', 'touch', '基准落点', '从肩部参考线向脚侧的距离'],

  ['more', 'stop', '底部抬高', '在预设底部高度上增加的距离'],
].map(([group,key,label,hint])=>{
  const [min,max]=ranges[key]
  const global=['grip','touch','stop'].includes(key)
  return {group,key,label,hint,min,max,step:1,unit:global?' cm':'°',scope:global?'global':'side'}
})
export default defineMotion({
 majorMuscles:[
  'pectoralis_major_sternocostal','pectoralis_major_clavicular','deltoid_anterior','triceps_lateral',
  'triceps_long','serratus_anterior','latissimus_dorsi','trapezius',
  'flexor_carpi_radialis','extensor_carpi_radialis_longus'
 ],
  task:taskDefinition,
  navigation:{icon:'bench',order:1},
  apiVersion:1,id:'bench',name:'杠铃卧推',version,
  duration,start:.215,
  phases:[
    {name:'下放',end:.46,target:.23},
    {name:'底部',end:.56,target:.51,keyframe:true},
    {name:'推起',end:1,target:.78},
  ],
  fields, display, presets, makePreset, initial:'optimal',
  menu:[
    {ids:['optimal','reference','greedy','custom']},
    {label:'动作示例',ids:['narrow','wide','wrist','open','tucked','shrug']},
    {label:'肩胛对照',ids:['still','neutralScapula','diff']}
  ],
  validate,createModel,
  legacy:{versions:[version,legacyVersion],storage:['motionlab.last-custom.2','motionlab.last-custom.1']},
  notice:data=>data.version===legacyVersion?'旧版手掌倾角已改用腕背伸 15°':null,
  readExtra:data=>{
    const {heatLevel=2,heatShift=-5}=data
    if(![0,1,2,3].includes(heatLevel)||![-5,0,5].includes(heatShift))throw Error('张力设置无效')
    if(data.strengthRatio!==undefined&&data.strength!==undefined)throw Error('模型力量设置冲突')
    const strength=data.strengthRatio!==undefined?strengthForRatio(data.strengthRatio):
      data.strength!==undefined?readStrength(data.strength):undefined
    return {massKg:readMass(data.massKg),...(strength!==undefined?{strength}:{}),...(data.heatLevel!==undefined||data.heatShift!==undefined?{heatLevel,heatShift}:{})}
  },
  analysis:{moments,sampleCycle}, search:optimum,
})
