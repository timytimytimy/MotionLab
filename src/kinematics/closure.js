// Pose-level constraints in a common Cartesian frame. No motion, rig or UI
// dependencies. Positions in metres, angles in radians. Never stretch links.
import {Quaternion,Vector3} from 'three'

export function checkSpan(a,b,d) {
  if (!(a>0 && b>0 && d>1e-9 && d<=a+b+1e-9 && d>=Math.abs(a-b)-1e-9))
    throw new RangeError('关节目标超出两段骨骼的可达范围')
}

// Pick the point nearest to preferred on the intersection of two spheres.
// Orthogonal projection onto the circle preserves the preferred branch.
export function closeChain({start,end,first,second,preferred}) {
  const axis=end.clone().sub(start),d=axis.length()
  checkSpan(first,second,d)
  axis.divideScalar(d)
  const at=(d*d+first*first-second*second)/(2*d)
  const radius=Math.sqrt(Math.max(0,first*first-at*at))
  const mid=start.clone().addScaledVector(axis,at)
  const offset=preferred.clone().sub(mid).projectOnPlane(axis)
  if(radius>1e-9 && offset.lengthSq()<1e-18)
    throw new RangeError('关节方向不确定，请提供非共线参考点')
  const point=mid.addScaledVector(offset.normalize(),radius)
  const error=Math.max(Math.abs(point.distanceTo(start)-first),
    Math.abs(point.distanceTo(end)-second))
  return {point,error}
}

// Soft directional goal. Minimise the weighted sum of squared chord
// distances to a rest direction and a requested direction on the unit sphere.
// weight < 1 keeps the solution in the rest hemisphere, including at opposition.
export function aimPrior(rest,goal,weight) {
  if(!(weight>=0 && weight<1))throw new RangeError('方向权重超出范围')
  const from=new Vector3().copy(rest).normalize()
  const to=from.clone().addScaledVector(goal.clone().normalize(),weight).normalize()
  return new Quaternion().setFromUnitVectors(from,to)
}
