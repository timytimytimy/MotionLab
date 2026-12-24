import {add,sub,mul,dot,norm,unit} from './motor.js'

// Endpoints in one frame. A cylinder is infinite along axis. Unroll the
// tangent-arc-tangent path to account for the rise along the cylinder.
export function span(a,b,wrap){
 const straight=()=>({length:norm(sub(a,b)),pull:unit(sub(a,b)),arc:0})
 if(!wrap)return straight()
 const {center,radius:r,axis}=wrap
 if(!(r>0)||axis&&norm(axis)<1e-10)throw RangeError('wrap geometry')
 const z=axis?unit(axis):[0,0,0],plane=x=>sub(x,mul(z,dot(z,x)))
 const u=plane(sub(a,center)),v=plane(sub(b,center))
 const A=norm(u),B=norm(v)
 if(Math.min(A,B)<r-1e-10)throw RangeError('attachment inside obstacle')
 const cos=Math.max(-1,Math.min(1,dot(u,v)/(A*B)))
 const arc=Math.acos(cos)-Math.acos(Math.min(1,r/A))-Math.acos(Math.min(1,r/B))
 if(arc<=0)return straight()
 const radial=sub(u,mul(v,dot(u,v)/(B*B)))
 if(norm(radial)<1e-10)throw RangeError('ambiguous wrap branch')
 const leg=x=>Math.sqrt(Math.max(0,x*x-r*r))
 const run=leg(A)+arc*r+leg(B),rise=dot(sub(a,b),z)
 const dir=add(mul(unit(v),-leg(B)/B),unit(radial),r/B)
 return {length:Math.hypot(run,rise),pull:unit(add(mul(dir,run),z,rise)),arc}
}

// Pose maps body-local attachments, via points and wraps to world space.
// Generalized forces follow virtual work. Angles in radians, lengths in m.
export function pathAt(pose,q,h=1e-5){
 const trace=x=>{
  const {points,wraps=[]}=pose(x)
  if(points.length<2)throw RangeError('path endpoints')
  const pieces=points.slice(1).map((b,i)=>span(points[i],b,wraps[i]))
  return {length:pieces.reduce((s,p)=>s+p.length,0),pieces}
 }
 const arms=q.map((v,j)=>{
  const x=q.slice();x[j]=v-h
  const lo=trace(x).length;x[j]=v+h
  return (lo-trace(x).length)/(2*h)
 })
 return {...trace(q),arms}
}

// Native sections are sampled as [radians, length, signed moment arm].
// Derive both outputs from a single Hermite potential, never extrapolate.
export function section(samples,q){
 const i=samples.findIndex((a,i)=>i&&a[0]>=q)
 if(i<1||q<samples[0][0])throw RangeError('path domain')
 const [x,l,r]=samples[i-1],[y,m,s]=samples[i]
 const d=y-x,t=(q-x)/d
 const b=-r*d,c=3*(m-l)-2*b+s*d,e=2*(l-m)+b-s*d
 return {length:l+t*(b+t*(c+t*e)),arm:-(b+t*(2*c+3*t*e))/d}
}

export function inertialPart(name,m,pos,q,radii){
 if(!(m>0)||radii.some(r=>!(r>0)))throw RangeError('segment '+name)
 return {name,m,pos,q:q.slice(),I:radii.map(r=>m*r*r)}
}
