// Planar articulated point masses. Each point has a lever [forward, up]
// for every ancestor. q is the absolute clockwise change of each link.
export function chainState(points,q,v,totalKg){
 const n=q.length,c=q.map(Math.cos),s=q.map(Math.sin)
 const M=Array.from(q,()=>q.map(()=>0)),rhs=q.map(()=>0),gradient=q.map(()=>0)
 let com=0,speed=0
 const parts=points.map(([kg,...levers])=>{
  let z=0,h=0,az=0,ay=0
  const J=[]
  for(let i=0;i<levers.length;i++){
   const [x,y]=levers[i],u=x*c[i]+y*s[i],w=y*c[i]-x*s[i]
   J.push([w,-u])
   z+=u;h+=w;az-=u*v[i]**2;ay-=w*v[i]**2
   gradient[i]+=kg*w/totalKg
   com+=kg*(u-x)/totalKg
   speed+=kg*w*v[i]/totalKg
  }
  J.forEach(([x,y],i)=>{
   rhs[i]+=kg*(-9.81*(levers[i][0]+y)-x*az-y*ay)
   J.forEach(([u,w],j)=>M[i][j]+=kg*(x*u+y*w))
  })
  return {kg,z,h,az,ay,J}
 })
 // Subtract the initial gravity torque, then solve M a = RHS + controls.
 function solve(torque){
  const A=M.map((row,i)=>[...row,rhs[i]+torque[i]])
  for(let i=0;i<n;i++){
   if(!(A[i][i]>1e-10))throw Error('惯量矩阵奇异')
   for(let j=i+1;j<n;j++){
    const f=A[j][i]/A[i][i]
    for(let k=i;k<=n;k++)A[j][k]-=f*A[i][k]
   }
  }
  const a=[]
  for(let i=n-1;i>=0;i--){
   let b=A[i][n]
   for(let j=i+1;j<n;j++)b-=A[i][j]*a[j]
   a[i]=b/A[i][i]
  }
  return a
 }
 function accelerate(alpha){
  return parts.map(({J,...p})=>{
   J.forEach(([x,y],i)=>{p.az+=x*alpha[i];p.ay+=y*alpha[i]})
   return p
  })
 }
 return {com,speed,gradient,solve,accelerate}
}
