import {solve} from '../../vendor/clarabel/clarabel.mjs'
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0)
// Keep Clarabel row ordering without allocating a dense identity per frame.
function sparse(n,emit){
 const p=[0],idx=[],v=[]
 const put=(i,x)=>{if(x!==0){idx.push(i);v.push(x)}}
 for(let j=0;j<n;j++){emit(j,put);p.push(v.length)}
 return [new Uint32Array(p),new Uint32Array(idx),new Float64Array(v)]
}
export function recruit({capacity:C,E,b,R,bias,axis,cos,weights,peakFloor,gradient,cones=[]},coneUnit=1000){
 const m=C.length,n=E[0].length
 const P=sparse(n,(j,put)=>put(j,2*(weights?.[j]??+(j<m))))
 const rhs=b.slice(),M=[],offset=E.length+2*m
 rhs.push(...Array(m).fill(1),...Array(m).fill(0))
 if(peakFloor)for(let i=0;i<m;i++){
  const row=Array(n).fill(0)
  row[i]=1
  row[n-1]=-1
  M.push(row)
  rhs.push(-peakFloor[i])
 }
 const linear=new Float64Array(gradient??n)
 if(peakFloor)linear[n-1]=1
 if(axis)for(const w of [axis,[cos,0,0],[0,cos,0],[0,0,cos]]){
  M.push(R[0].map((_,j)=>-(R[0][j]*w[0]+R[1][j]*w[1]+R[2][j]*w[2])/coneUnit))
  rhs.push(dot(w,bias)/coneUnit)
 }
 // Extra affine second-order cones: ||bias + A x|| <= bound + L x.
 for(const {bound,bias:B,A,linear:L} of cones){
  if(!Number.isFinite(bound)||L&&L.length!==n||B.length!==A.length||A.some(t=>t.length!==n))throw Error('contact cone')
  M.push(L?L.map(v=>-v):Array(n).fill(0),...A.map(t=>t.map(v=>-v)))
  rhs.push(bound,...B)
 }
 const A=sparse(n,(j,put)=>{
  for(let i=0;i<E.length;i++)put(i,E[i][j])
  if(j<m){put(E.length+j,1);put(E.length+m+j,-1)}
  for(let i=0;i<M.length;i++)put(offset+i,M[i][j])
 })
 const r=solve(...P,linear,...A,new Float64Array(rhs),n,offset+M.length,
 JSON.stringify({zero:E.length,nonneg:peakFloor?3*m:2*m,soc:[...(axis?[4]:[]),...cones.map(c=>1+c.bias.length)],exp:0,power:[]}),
 JSON.stringify({verbose:false,max_iter:200,time_limit:1e10,tol_gap_abs:1e-8,tol_gap_rel:1e-8}))
 if(r.status!=='optimal')return {status:r.status}
 const x=Array.from(r.x)
 const reaction=R.map((row,i)=>dot(row,x)+bias[i])
 return {y:C.map((c,i)=>Math.min(1,Math.max(0,x[i]))*c),x,reaction,reactionN:Math.hypot(...reaction)}
}
