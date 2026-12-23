import load from '../../../../vendor/opensim/osim.mjs'
import {recruit} from './recruit.js'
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
// Pivoted, twice orthogonalized row basis. Carry b through identical row operations.
function reduce(M,rhs){
 const E=[],b=[],rows=M.map((r,j)=>({r,v:rhs[j]}))
 let max=0
 while(rows.length){
  rows.sort((a,b)=>dot(b.r,b.r)-dot(a.r,a.r))
  const {r,v}=rows.shift(),n=norm(r)
  if(!E.length)max=n
  if(n<max*1e-8)break
  const p=mul(r,1/n),z=v/n
  E.push(p);b.push(z)
  for(const row of rows)for(let k=0;k<2;k++){
   const h=dot(row.r,p);row.r=sub(row.r,mul(p,h));row.v-=h*z
  }
 }
 if(E.length!==14)throw Error('rank '+E.length)
 return {E,b}
}
export async function makeOpenSim(xml,logger=console.warn,wasmBinary){
 const api=await load({printErr:logger,print:logger,...(wasmBinary?{wasmBinary,locateFile:path=>path}:{})})
 api.FS.writeFile('bench.osim',xml)
 const ptr=api._bufferML()/8
 const read=(i,n)=>Array.from(api.HEAPF64.subarray(ptr+i,ptr+i+n))
 function call(op,x=[]){
  api.HEAPF64.set(x,ptr)
  if(api._callML(op))throw Error('OpenSim stage '+op)
 }
 call(0)
 const def=read(0,17),lo=read(29,4),hi=read(46,4)
 def.fill(0,0,6)
 const pos=()=>[read(60,3),read(63,3),read(66,3)]
 function fit({target:t,neutral,neutralBottom},seed){
  call(1,def)
  const shift=sub(pos()[0],neutralBottom[0]);shift[2]=0
  const q=def.slice();q[9]+=t.elevation_shift*rad
  const offset=d=>{q[8]=def[8]-d*rad;call(1,q);return (def[8]-read(77,1)[0])/rad-t.retract}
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
  const projected=read(69,17);projected[16]=q[16]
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
  const solution=read(69,17)
  if(!(err<=1e-4&&Math.abs(lower)<=.06&&dot(sub(e,s),cross(normal,axis))>=0&&Math.abs((def[8]-solution[8])/rad-t.retract)<.001)
      ||(weight&&(flex<lo[3]||flex>hi[3])))return {error:'unreachable',err}
  return {q:solution,bar:sub(bar,[lower,0,0]),lower:lower*1000,err}
 }
 return task=>{
  const begin=performance.now()
  const fitted=fit(task.query,task.seed)
  if(fitted.error)return fitted
  const {q,bar,lower}=fitted
  const ti=performance.now()
  call(3,[...q,...bar])
  const axis=read(100,3),cos=read(103,1)[0],capacity=read(104,33)
  const zero=read(137,20),columns=list(41,i=>sub(read(157+i*20,20),zero))
  const rows=list(20,i=>columns.map(c=>c[i]))
  const eq=reduce(rows.slice(0,17),mul(zero.slice(0,17),-1))
  const ts=performance.now()
  const problem={...eq,capacity,R:rows.slice(17),bias:zero.slice(17),axis,cos,elbowScale:20}
  // A numerically optimal result can still fail physical replay. Retry only
  // equivalent scalings and keep all the original acceptance checks.
  let error='unknown'
  for(const unit of [1000,100,10000,10,1,500,5000]){
   const r=recruit(problem,unit)
   if(!r.x){
    if(unit===1000&&!['unknown','numerical_error'].includes(r.status))return {error:r.status,q}
    if(error!=='replay')error=r.status
    continue
   }
   const tc=performance.now()
   call(4,r.x)
   const accel=Math.max(...read(100,17).map(Math.abs)),reaction=read(117,3)
   const cone=norm(reaction)*cos-dot(reaction,axis)
   if(![...r.x,...r.y,accel,cone,r.gh,lower].every(Number.isFinite)||accel>0.01||cone>1e-4||
      Math.abs(norm(reaction)-r.gh)>.01||r.x.slice(0,33).some(x=>x< -1e-6||x>1+1e-6)){
    error='replay'
    continue
   }
   return {...r,q,lower,accel,cone,coneUnit:unit,replay:norm(reaction),parts:[ti-begin,ts-ti,tc-ts,performance.now()-tc]}
  }
  return {error,q}
 }
}
