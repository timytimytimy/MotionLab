// Fixed control over each step. Discontinuities belong on step boundaries.
export function step(rhs,state,control,dt){
 if(!Number.isFinite(dt)||dt<=0)throw RangeError('时间步无效')
 const at=(k,h)=>state.map((x,i)=>x+h*k[i])
 const a=rhs(state,control),b=rhs(at(a,dt/2),control)
 const c=rhs(at(b,dt/2),control),d=rhs(at(c,dt),control)
 const next=state.map((x,i)=>x+dt*(a[i]+2*b[i]+2*c[i]+d[i])/6)
 if(!next.every(Number.isFinite))throw RangeError('积分发散')
 return next
}

// Coordinates [forward, up], positive pitch towards the front.
// Exact kinematics of a rigid cluster around a stationary pivot.
export function rotateCluster(parts,q,v,alpha){
 const c=Math.cos(q),s=Math.sin(q)
 return parts.map(([kg,x,y])=>{
  const z=x*c+y*s,h=y*c-x*s
  return {kg,z,h,az:h*alpha-z*v*v,ay:-z*alpha-h*v*v}
 })
}

// Newton-Euler inverse for point masses with optional out-of-plane inertia.
// Force on system from the ground and its line of action at y=0.
export function inverseSagittal(parts,g=9.81){
 let vertical=0,forward=0,moment=0
 for(const {kg,z,h,az=0,ay=0,inertia=0,alpha=0} of parts){
  vertical+=kg*(g+ay)
  forward+=kg*az
  moment+=kg*(z*(g+ay)-h*az)-inertia*alpha
 }
 if(![vertical,forward,moment].every(Number.isFinite))throw RangeError('逆动力学输入无效')
 return {vertical,forward,moment,cop:vertical>0?moment/vertical:null}
}

// A free vertical mass with a unilateral floor. Constant applied force,
// exact event time, perfectly inelastic impact. Impulse excludes support.
export function floorStep({height,speed},kg,force,dt){
 if(![height,speed,kg,force,dt].every(Number.isFinite)||height<0||kg<=0||dt<=0)throw RangeError('接触参数无效')
 const a=force/kg-9.81
 const end=(h,v,impulse,normalImpulse,eventTime)=>({height:h,speed:v,impulse,normalImpulse,eventTime,closed:h===0&&v===0&&a<=0})
 const fromRest=(t,J)=>a<=0?end(0,0,J,-kg*a*(dt-t),t):end(a*(dt-t)**2/2,a*(dt-t),J,0,t)
 if(!height&&speed<=0)return fromRest(0,-kg*speed)
 const disc=speed**2-2*a*height
 if(disc>=0&&(speed<0||a<0)){
  const impact=Math.sqrt(disc)
  const t=speed<0?2*height/(impact-speed):(-speed-impact)/a
  if(t>=0&&t<=dt)return fromRest(t,kg*impact)
 }
 return end(height+speed*dt+a*dt*dt/2,speed+a*dt,0,0,null)
}
