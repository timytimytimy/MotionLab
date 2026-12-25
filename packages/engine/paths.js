import {add,sub,mul,dot,norm,unit,cross} from './motor.js'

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

// Tangency points on a finite cylinder. Winding is the signed direction
// about its axis, selected by anatomy. Zero chooses the shortest branch.
export function cylinder(a,b,{center,axis,radius:r,height,winding=0,continuous=false}){
 const z=unit(axis),u=sub(a,center),v=sub(b,center),x=dot(u,z),y=dot(v,z)
 const U=add(u,z,-x),V=add(v,z,-y),A=norm(U),B=norm(V)
 if(!(r>0&&norm(axis)>1e-10))throw RangeError('wrap cylinder')
 if(A<=r||B<=r)return null
 const signed=Math.atan2(dot(z,cross(U,V)),dot(U,V))
 const alpha=Math.acos(r/A),beta=Math.acos(r/B)
 // Preserve a prescribed posterior route past the antipode.
 if(Math.abs(signed)<=alpha+beta&&!(continuous&&signed*winding<0&&Math.abs(signed)>Math.PI/2))return null
 const side=winding||Math.sign(signed)
 const arc=(side*signed<0?2*Math.PI:0)+side*signed-alpha-beta
 const left=Math.sqrt(A*A-r*r),right=Math.sqrt(B*B-r*r),run=left+r*arc+right
 const slope=(y-x)/run
 const tangent=(P,t,h)=>add(add(center,z,h),add(mul(P,Math.cos(t)),cross(z,P),Math.sin(t)),r/norm(P))
 const h0=x+slope*left,h1=y-slope*right
 if(Math.min(h0,h1)>height/2||Math.max(h0,h1)<-height/2)return null
 return {start:tangent(U,side*alpha,h0),end:tangent(V,-side*beta,h1),
  arcLength:r*arc*Math.hypot(1,slope),winding:side}
}

// Two separated cylinders: alternate tangent contacts on the common
// free span. Converge both positions before differentiating the path.
export function routedSpan(a,b,objects){
 const hits=objects.map(()=>null)
 let settled=false
 for(let iteration=0;iteration<24;iteration++){
  let change=0
  for(const [i,obj] of objects.entries()){
   const lo=hits[i-1]?.end??a,hi=hits[i+1]?.start??b
   const old=hits[i],hit=cylinder(lo,hi,obj)
   if(!!old!==!!hit)change=Infinity
   else if(hit)change=Math.max(change,norm(sub(hit.start,old.start)),norm(sub(hit.end,old.end)))
   hits[i]=hit
  }
  if(change<1e-9||objects.length===1){settled=true;break}
 }
 let p=a,length=0
 for(const hit of hits)if(hit){
  length+=norm(sub(hit.start,p))+hit.arcLength
  p=hit.end
 }
 return {length:length+norm(sub(b,p)),pull:unit(sub(p,b)),settled,hits}
}
