import {add,sub,mul,dot,cross} from './motor.js'

// Column Jacobians at a constrained pose. The angular derivative is
// expressed in segment coordinates to match principal inertia axes.
export function linearize(at,q,h=1e-4){
 const parts=at(q)
 const J=q.map((_,j)=>{
  const change=d=>at(q.map((x,i)=>i===j?x+d:x))
  const a=change(-h),b=change(h)
  return parts.map(({q:r},k)=>{
   const align=v=>dot(v,r)<0?mul(v,-1):v
   const d=mul(sub(align(b[k].q),align(a[k].q)),.5/h)
   const u=r.slice(0,3),v=d.slice(0,3)
   const omega=mul(sub(sub(mul(v,r[3]),mul(u,d[3])),cross(u,v)),2)
   return {v:mul(sub(b[k].pos,a[k].pos),.5/h),omega}
  })
 })
 const M=J.map(a=>J.map(b=>parts.reduce((s,{m,I},k)=>s+m*dot(a[k].v,b[k].v)+
  dot(a[k].omega,b[k].omega.map((w,j)=>w*I[j])),0)))
 const gravity=J.map(a=>parts.reduce((s,{m},i)=>s+9.81*m*a[i].v[1],0))
 const height=J.map(a=>a.at(-1).v[1]),travel=J.map(a=>a.at(-1).v[2])
 return {M,gravity,height,travel}
}

export function solveMass(M,f){
 const A=M.map((row,i)=>[...row,f[i]])
 for(let j=0;j<A.length;j++){
  const d=A[j][j]
  if(!(d>1e-9))throw RangeError('singular mass matrix')
  A[j]=mul(A[j],1/d)
  for(let i=0;i<A.length;i++)if(i!==j)A[i]=add(A[i],A[j],-A[i][j])
 }
 return A.map(row=>row.at(-1))
}

// Short-range linear perturbation about a loaded equilibrium. Implicit
// damping and stiffness, no target clock, no future samples. External
// supports for a locked coordinate are explicitly returned.
export function advance({M},state,{force,K,D,locked=[]},dt){
 const {q,v}=state
 const free=q.map((_,i)=>i).filter(i=>!locked.includes(i))
 const A=M.map((r,i)=>r.map((x,j)=>x+dt*(D[i][j]+dt*K[i][j])))
 const b=M.map((r,i)=>dot(r,v)+dt*(force[i]-dot(K[i],q)))
 const u=solveMass(free.map(i=>free.map(j=>A[i][j])),free.map(i=>b[i]))
 const next=q.map((_,i)=>u[free.indexOf(i)]??0)
 const support=A.map((r,i)=>(dot(r,next)-b[i])/dt)
 return {q:add(q,next,dt),v:next,support}
}
