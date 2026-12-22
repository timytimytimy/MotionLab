// Planar wrist model. Bar axis X, Y up, Z towards feet.
// Angles in the YZ plane run from +Y towards +Z. Extension turns the
// metacarpal towards the head relative to the forearm.
const rad=Math.PI/180
export function calibrate(handQ,grip,middle){
  const m=middle.clone().applyQuaternion(handQ)
  const neutral=Math.atan2(m.z,m.y)
  return {neutral,dx:grip.x,h:Math.hypot(grip.y,grip.z),
    phase:Math.atan2(grip.z,grip.y)-neutral}
}
export function wristConfig(calibration,extension){
  const {neutral,dx,h,phase}=calibration
  const theta=extension*rad,beta=phase-theta
  return {dx,h,theta,neutral,c:h*Math.cos(beta),s:h*Math.sin(beta)}
}
// The grip offset along X is invariant. The YZ projection of the forearm
// and the projected grip offset form a triangle with fixed included angle.
export function maxHeight(a,b,x,z,q){
  let d=a+b+q.h
  for(let i=0;i<12;i++){
    const lateral=x*(1-a/d)
    const projected=Math.sqrt(Math.max(0,b*b-lateral*lateral))
    const next=a+Math.sqrt(b*b+q.h*q.h+2*q.c*projected)
    if(Math.abs(next-d)<1e-12){d=next;break}
    d=next
  }
  return Math.sqrt(Math.max(0,d*d-x*x-z*z))
}
// Compute E and W relative to S. The elbow is in the plane spanned
// by the shoulder-to-grip line (corrected for grip X) and the elbow pole.
// Solve the law of cosines for m, the upper arm's projection on that line.
export function linkage(out,a,b,x,y,z,px,pz,q){
  const D=x*x+y*y+z*z,d=Math.sqrt(D)
  const ux=x/d,uy=y/d,uz=z/d
  const dot=px*ux-1.25*uy+pz*uz
  let vx=px-dot*ux,vy=-1.25-dot*uy,vz=pz-dot*uz
  const norm=Math.sqrt(vx*vx+vy*vy+vz*vz)
  vx/=norm;vy/=norm;vz/=norm
  const base=(D+a*a-b*b-q.h*q.h)/(2*d)
  let m=base-q.c*b/d,converged=false
  for(let i=0;i<16;i++){
    const r=Math.sqrt(Math.max(0,a*a-m*m))
    const lateral=x-m*ux-r*vx
    const next=base-q.c*Math.sqrt(Math.max(0,b*b-lateral*lateral))/d
    if(Math.abs(next-m)<1e-12){m=next;converged=true;break}
    m=next
  }
  if(!converged || m>a || m< -a){
    let lo=-a,hi=a
    for(let i=0;i<48;i++){
      m=(lo+hi)/2
      const lateral=x-m*ux-Math.sqrt(Math.max(0,a*a-m*m))*vx
      if(m<base-q.c*Math.sqrt(Math.max(0,b*b-lateral*lateral))/d)lo=m
      else hi=m
    }
  }
  const r=Math.sqrt(Math.max(0,a*a-m*m))
  const ex=m*ux+r*vx,ey=m*uy+r*vy,ez=m*uz+r*vz
  const lateral=x-ex, fy=y-ey,fz=z-ez
  const projected=Math.sqrt(Math.max(0,b*b-lateral*lateral))
  const k=projected+q.c,den=k*k+q.s*q.s
  const cos=(fy*k+fz*q.s)/den,sin=(fz*k-fy*q.s)/den
  out.ex=ex;out.ey=ey;out.ez=ez
  out.wx=x;out.wy=ey+cos*projected;out.wz=ez+sin*projected
  out.cos=cos;out.sin=sin
  out.valid=Math.abs(cos*cos+sin*sin-1)<1e-7 && projected>1e-7
  return out
}
