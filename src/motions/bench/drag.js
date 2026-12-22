// Map a pointer gesture to one parameter along its projected motion tangent.
// Tiny projections (e.g. changing grip in side view) use horizontal scrubbing.
export function dragAxis(a,b,span) {
  const dx=b.x-a.x,dy=b.y-a.y,d=Math.hypot(dx,dy)
  if(d/span<.24)return {x:1,y:0,scale:5}
  return {x:dx/d,y:dy/d,scale:Math.min(15,Math.max(3,d/span))}
}
export function dragValue(axis,dx,dy,start,{min,max,step}) {
  const steps=Math.round((dx*axis.x+dy*axis.y)/(axis.scale*step))
  return Math.max(min,Math.min(max,start+steps*step))
}
export const parts={
  hand:{name:'手腕',keys:['grip','palm']},
  elbow:{name:'肘部',keys:['flare']},
  shoulder:{name:'肩胛',keys:['retract','lift','up','travel','shrug']},
  bar:{name:'杠铃',keys:['touch','stop']}
}
export function anchor(pose,part,side,key){
  if(part==='bar')return {x:0,y:pose.y,z:pose.z}
  const arm=pose[side]
  if(part==='hand')return key==='palm'?arm.W:arm.G
  if(part==='elbow')return arm.E
  return arm.S
}
