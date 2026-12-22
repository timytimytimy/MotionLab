import {defineMotion} from '../../core/motion.js'
import {createSkeleton} from '../../shared/skeleton.js'
import {bodyProfile} from '../../shared/body.js'
import {captureFrame} from '../../core/frame.js'
import {Vector3} from 'three'

const id="elbow-demo"
const version='motionlab.'+id+'/1'
const presets={
  normal:{name:'屈肘',angle:100,hint:'观察前臂绕肘关节转动。'},
  short:{name:'小幅度',angle:45,hint:'减小旋转幅度，保持上臂姿态。'},
  custom:{name:'自定义方案',hint:'恢复上次编辑的幅度。'}
}
function validate({parameters}){
  const a=parameters?.angle
  if(!Number.isInteger(a)||a<0||a>120)throw Error('屈肘旋转角无效')
  return {angle:a}
}
function createModel(source){
  const body=bodyProfile(source)
  const rig={...createSkeleton(body),body}
  const hinge=body.axes.forearm_l.dof.flexion
  const axis=new Vector3(...hinge).normalize()
  function solve(p,t){
    const angle=p.angle*(1-Math.cos(2*Math.PI*t))/2
    rig.bones.forearm_l.quaternion.setFromAxisAngle(axis,angle*Math.PI/180)
    rig.root.updateMatrixWorld(true)
    return {...captureFrame(rig,id,t),angle}
  }
  return {dimensions:{...body.dimensions},solve}
}
export default defineMotion({
  apiVersion:1,id,name:"屈肘示例",version,duration:3,start:.25,
  phases:[{name:'屈曲',end:.5,target:.25},{name:'伸展',end:1,target:.75}],
  fields:[{group:'arm',key:'angle',label:'最大旋转角',scope:'global',unit:'°',min:0,max:120,step:1}],
  initial:'normal',menu:[{ids:Object.keys(presets)}],presets,
  makePreset(key,custom){
    if(key==='custom'&&custom)return validate({parameters:custom})
    return {angle:presets[key].angle??presets.normal.angle}
  },
  validate,createModel
})
