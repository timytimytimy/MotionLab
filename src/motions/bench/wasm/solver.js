import {openModel} from '../../../../packages/adapter-opensim/runtime.js'
import spec from './model.json' with {type:'json'}
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), norm=v=>Math.hypot(...v),unit=v=>mul(v,1/norm(v))
const mul=(a,s)=>a.map(v=>v*s),sub=(a,b)=>a.map((v,i)=>v-b[i]),add=(a,b)=>a.map((v,i)=>v+b[i])
const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a]
const rad=Math.PI/180,clamp=(v,l,h)=>Math.max(l,Math.min(v,h))
const list=(n,f)=>Array.from({length:n},(_,i)=>f(i))
function linear(A,b){
 const n=b.length,W=A.map((row,i)=>[...row,b[i]])
 for(let j=0;j<n;j++){
  let p=j
  for(let k=j+1;k<n;k++)if(Math.abs(W[k][j])>Math.abs(W[p][j]))p=k
  if(Math.abs(W[p][j])<1e-14)return null
  ;[W[j],W[p]]=[W[p],W[j]]
  W[j]=mul(W[j],1/W[j][j])
  for(let i=0;i<n;i++)if(i!==j)W[i]=sub(W[i],mul(W[j],W[i][j]))
 }
 return W.map(a=>a[n])
}
// Bounded damped Newton steps on wrist xyz and elbow plane.
function root(fun,start,lo,hi){
 let x=start.slice(),v=fun(x)
 for(let n=0;n<36&&norm(v)>1e-10;n++){
  const JT=x.map((_,j)=>{const a=x.slice();a[j]+=1e-6;return mul(sub(fun(a),v),1e6)})
  const H=JT.map(col=>JT.map(c=>dot(c,col))),rhs=JT.map(c=>-dot(c,v))
  let improved=false
  for(const damping of [0,1e-6,1e-3,.1]){
   const dx=linear(H.map((row,i)=>row.map((z,j)=>i===j?z+damping:z)),rhs)
   if(!dx)continue
   for(let scale=1;scale>=.03125;scale/=2){
    const y=add(x,mul(dx,scale)).map((a,i)=>clamp(a,lo[i],hi[i])),w=fun(y)
    if(norm(w)<norm(v)){x=y;v=w;improved=true;break}
   }
   if(improved)break
  }
  if(!improved)break
 }
 return {x,err:norm(fun(x))}
}
export async function makeOpenSim(xml,logger=console.warn,wasmBinary){
 const model=await openModel({spec,xml,logger,wasmBinary})
 const {defaults:def,pose:call,positions:pos,coordinates}=model
 const lo=model.lower.slice(12,16),hi=model.upper.slice(12,16)
 def.fill(0,0,6)
 function fit({target:t,neutral,neutralBottom},seed){
  call(1,def)
  const shift=sub(pos()[0],neutralBottom[0]);shift[2]=0
  const q=def.slice();q[9]+=t.elevation_shift*rad
  const offset=d=>{q[8]=def[8]-d*rad;call(1,q);return (def[8]-coordinates()[8])/rad-t.retract}
  let l=-25,h=30,a=offset(l),b=offset(h)
  let p=l,u0=a,z=h,u1=b
  if(a*b>0)return {error:'offset range'}
  for(let i=0;i<32;i++){
   const guess=z-u1*(z-p)/(u1-u0)
   const v=(guess>=l && guess<=h)?guess:(l+h)/2,c=offset(v)
   p=z;u0=u1;z=v;u1=c
   if(Math.abs(c)<1e-9)break
   if(c*a>0){l=v;a=c}else{h=v;b=c}
  }
  const [S,E,W,G]=t.points,bar=add(neutral[3],shift),w=sub(bar,sub(G,W)),shoulder=pos()[0]
  const se=sub(E,S),ew=sub(W,E),flex=Math.acos(clamp(dot(unit(se),unit(ew)),-1,1))
  const u=clamp((85-flex/rad)/40,0,1),weight=u**3*(10-15*u+6*u*u)
  q[16]=75*rad
  // The elbow and forearm are downstream of the AC constraint.
  const projected=coordinates();projected[16]=q[16]
  call(1,projected)
  const residual=x=>{
   projected.splice(12,4,...x);call(2,projected)
   const [s,e,c]=pos(),dest=w.slice()
   if(weight)dest[0]=c[0]
   const plane=unit(cross(unit(sub(dest,shoulder)),se))
   return [(1-weight)*(c[0]-w[0])-weight*norm(ew)*(x[3]-flex),c[1]-w[1],c[2]-w[2],dot(plane,sub(e,s))]
  }
  const starts=weight>.5?[[65*rad,80*rad,20*rad,flex],[40*rad,80*rad,20*rad,flex],[80*rad,80*rad,0,flex]]:
   [mul([20,85,20,90],rad),mul([60,80,0,75],rad)]
  if(seed)starts.unshift(seed.map((v,i)=>clamp(v,lo[i],hi[i])))
  let err=Infinity
  for(const start of starts){
   err=root(residual,start,lo,hi).err
   if(err<=1e-8)break
  }
  const [s,e,c]=pos(),lower=weight?w[0]-c[0]:0
  const axis=unit(sub(sub(w,[lower,0,0]),shoulder)),normal=unit(cross(axis,se))
  const solution=coordinates()
  if(!(err<=1e-4&&Math.abs(lower)<=.06&&dot(sub(e,s),cross(normal,axis))>=0&&Math.abs((def[8]-solution[8])/rad-t.retract)<.001)
      ||(weight&&(flex<lo[3]||flex>hi[3])))return {error:'unreachable',err}
  return {q:solution,bar:sub(bar,[lower,0,0]),lower:lower*1000,err}
 }
 return task=>{
  const fitted=fit(task.query,task.seed)
  if(fitted.error)return fitted
  const {q,bar,lower}=fitted
  const {forceN,scales}=task.query.demand
  const loads=[{point:bar,forceN}]
  let r=model.solve(q,loads,scales)
  // Never reinterpret an IK failure as weakness. Preserve the relative
  // muscle restrictions and original objective when lifting capacity bounds.
  if(task.query.demand.matchLoad){
   for(const gain of [2,4,8,16]){
    if(!['infeasible','primal_infeasible'].includes(r.error))break
    const weights=[...scales.map(()=>gain*gain),...spec.controls.map(()=>0)]
    r=model.solve(q,loads,scales.map(v=>v*gain),weights)
    if(!r.error)r.gain=gain
   }
  }
  if(r.error)return r
  return {...r,q,lower,gh:r.reactionN,elbow:r.controls.elbow_actuator*20}
 }
}
