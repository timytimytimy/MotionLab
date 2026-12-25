import {hinge as taskDefinition} from '../../tasks/lifts.js'
import {defineMotion} from '../../core/motion.js'
import {createSkeleton} from '../../human/skeleton.js'
import {bodyProfile} from '../../human/body.js'
import {captureFrame} from '../../core/frame.js'
import {Vector3} from 'three'

import {createSimulation} from '../../simulation/kernel.js'
import {verticalForce} from '../../biomechanics/load.js'

const duration=3
const id='elbow-demo'
const version='motionlab.'+id+'/1'
const presets={
  normal:{name:'屈肘',angle:100,hint:'观察前臂绕肘关节转动。'},
  short:{name:'小幅度',angle:45,hint:'减小旋转幅度，保持上臂姿态。'},
  custom:{name:'自定义方案',hint:'恢复上次编辑的幅度。'}
}
function validate({parameters}){
  const a=parameters?.angle
  if(!Number.isInteger(a)||a<0||a>120)throw Error('屈肘旋转角无效')
  const rhythm=parameters.rhythm??'smooth'
  if(!['smooth','steady'].includes(rhythm))throw Error('动作节奏无效')
  return {angle:a,rhythm}
}
function angleAt(p,t){
  const fraction=p.rhythm==='steady'?1-Math.abs(2*t-1):(1-Math.cos(2*Math.PI*t))/2
  return p.angle*fraction
}
function createModel(source){
  const body=bodyProfile(source)
  const rig={...createSkeleton(body),body}
  const hinge=body.axes.forearm_l.dof.flexion
  const axis=new Vector3(...hinge).normalize()
  function solve(p,t){
    const angle=angleAt(p,t)
    rig.bones.forearm_l.quaternion.setFromAxisAngle(axis,angle*Math.PI/180)
    rig.root.updateMatrixWorld(true)
    return {...captureFrame(rig,id,t),angle}
  }
  const simulation=createSimulation({id,body,
    duration,pose:solve,
    loads(frame,p,{massKg=0}) {
      if(!Number.isFinite(massKg)||massKg<0)throw new RangeError('手部负重无效')
      return {l:{points:{elbow:frame.joints.forearm_l.world},
        contacts:[{point:frame.joints.hand_l.world,forceN:[0,-verticalForce(massKg),0],
          source:'assumed-hand-load',path:['elbow']}]}}
    }
  })
  return {dimensions:{...body.dimensions},...simulation}
}
export default defineMotion({
 majorMuscles:[
  'biceps_brachii_long','biceps_brachii_short','brachialis','brachioradialis',
  'triceps_long','triceps_lateral'
 ],
  task:taskDefinition,
  navigation:{icon:'arm',order:100},
  apiVersion:1,id,name:'屈肘示例',version,duration,start:.25,
  phases:[{name:'屈曲',end:.5,target:.25},{name:'伸展',end:1,target:.75}],
  display:{
    stageControls:true,
    groups:[{id:'arm',label:'左肘',hint:'以模型初始姿态为零位，仅演示单关节运动。'}],
    cameras:[{id:'front',label:'正面',pose:[0,0,2.1,.9,0]},
      {id:'side',label:'侧面',pose:[90,0,2.1,.9,0]},
      {id:'iso',label:'立体',pose:[60,4,2.1,.9,.12]}],
    muscles:[
      {id:'flexors',label:'肱二头肌',meshes:['biceps_brachii_long','biceps_brachii_short'],role:'flexor'},
      {id:'extensors',label:'肱三头肌',meshes:['triceps_long','triceps_lateral','triceps_medial'],role:'extensor'}
    ],
    metrics:[{id:'rotation',label:'当前旋转角',unit:'°',read:frame=>frame.angle,curve:angleAt}]
  },
  fields:[{group:'arm',key:'angle',label:'最大旋转角',scope:'global',unit:'°',min:0,max:120,step:1},
    {group:'arm',key:'rhythm',label:'动作节奏',scope:'global',
      options:[{value:'smooth',label:'平滑变速'},{value:'steady',label:'匀速'}]}],
  initial:'normal',menu:[{ids:Object.keys(presets)}],presets,
  makePreset(key,custom){
    if(key==='custom'&&custom)return validate({parameters:custom})
    return validate({parameters:{angle:presets[key].angle??presets.normal.angle}})
  },
  validate,createModel
})
