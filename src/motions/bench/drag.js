export const parts={
  hand:{name:'手腕',keys:['grip','palm']},
  elbow:{name:'肘部',keys:['flare']},
  shoulder:{name:'肩胛',keys:['retract','lift','up','travel','shrug']},
  bar:{name:'杠铃',single:true,hidden:vis=>!vis.bar||vis.isolate,keys:['touch','stop']}
}
export function anchor(pose,part,side,key){
  if(part==='bar')return {x:0,y:pose.y,z:pose.z}
  const arm=pose[side]
  if(part==='hand')return key==='palm'?arm.W:arm.G
  if(part==='elbow')return arm.E
  return arm.S
}
