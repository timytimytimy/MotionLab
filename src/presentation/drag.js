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
