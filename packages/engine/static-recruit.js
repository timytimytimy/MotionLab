// Minimum sum of squared activations, subject to A*x = b and 0 <= x <= 1.
// Work in the small dual (one variable per DOF). A column is the signed
// moment produced by a muscle at full active capacity. No reserve actuators.
const dot=(a,b)=>{let r=0;for(let i=0;i<a.length;i++)r+=a[i]*b[i];return r}
function direction(H,g){
 const n=g.length,d=g.slice()
 // The damping is only for the Newton step, never for the equilibrium check.
 for(let i=0;i<n;i++){
  H[i][i]+=1e-5
  for(let j=0;j<i;j++){
   const k=H[i][j]/H[j][j]
   d[i]-=k*d[j]
   for(let l=j+1;l<n;l++)H[i][l]-=k*H[j][l]
  }
 }
 for(let i=n-1;i>=0;i--){
  for(let j=i+1;j<n;j++)d[i]-=H[i][j]*d[j]
  d[i]/=H[i][i]
 }
 return d
}
export function recruitStatic(arms,capacity,passive,demand,matchLoad=false,_pose,upper){
 const bound=matchLoad?Infinity:1
 const n=demand.length,scale=100
 const b=demand.map((v,j)=>(v-arms.reduce((sum,r,i)=>sum+r[j]*passive[i],0))/scale)
 const A=arms.map((r,i)=>r.map(v=>v*capacity[i]/scale))
 if(!b.every(Number.isFinite)||A.some(r=>r.length!==n||!r.every(Number.isFinite)))throw Error('Invalid muscle equilibrium')
 let y=b.map(()=>0)
 const dual=z=>{
  let value=-dot(b,z)
  for(const [i,a] of A.entries()){
   const limit=upper?.[i]??bound
   const u=dot(a,z)
   if(u>0)value+=u>=limit?limit*(u-.5*limit):.5*u*u
  }
  return value
 }
 for(let iter=0;iter<45;iter++){
  const g=b.slice(),H=b.map(()=>new Float64Array(n)),x=[]
  for(const [i,a] of A.entries()){
   const limit=upper?.[i]??bound
   const u=dot(a,y),v=Math.min(limit,Math.max(0,u))
   x.push(v)
   for(let j=0;j<n;j++){
    g[j]-=v*a[j]
    if(u>=0&&u<limit)for(let k=0;k<n;k++)H[j][k]+=a[j]*a[k]
   }
  }
  const residualNm=Math.max(...g.map(Math.abs))*scale
  if(residualNm<1e-5)return {x,y:x.map((v,i)=>v*capacity[i]),residualNm}
  const step=direction(H,g),slope=dot(g,step),cost=dual(y)
  let alpha=1
  for(;;){
   const trial=y.map((v,i)=>v+alpha*step[i])
   const value=dual(trial)
   if(value<=cost-.0001*alpha*slope){y=trial;break}
   // Near a stationary point, subtracting two full objectives can lose
   // the entire improvement. Only accept a roundoff tie if the trial
   // independently closes every signed moment at the original tolerance.
   if(alpha===1&&value-cost<=Number.EPSILON*(A.length+1)*Math.max(1,Math.abs(cost))){
    const forces=A.map((a,i)=>Math.min(upper?.[i]??bound,Math.max(0,dot(a,trial))))
    const gap=Math.max(...b.map((v,j)=>Math.abs(v-A.reduce((sum,a,i)=>sum+a[j]*forces[i],0))))*scale
    if(gap<1e-5){y=trial;break}
   }
   alpha*=.5
   if(alpha<1e-14)return {error:'convergence'}
  }
  // For any feasible x, b·y cannot exceed the support of the unit box.
  if(!matchLoad&&dot(b,y)>A.reduce((v,a,i)=>v+(upper?.[i]??1)*Math.max(0,dot(a,y)),0)+1e-7)return {error:'capacity'}
 }
 return {error:'convergence'}
}
