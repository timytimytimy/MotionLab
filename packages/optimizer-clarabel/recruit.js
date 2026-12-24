import {solve} from '../../vendor/clarabel/clarabel.mjs'
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0)
function csc(M){
 const p=[0],idx=[],v=[]
 for(let j=0;j<M[0].length;j++){
  for(let i=0;i<M.length;i++)if(M[i][j]!==0){idx.push(i);v.push(M[i][j])}
  p.push(v.length)
 }
 return [new Uint32Array(p),new Uint32Array(idx),new Float64Array(v)]
}
export function recruit({capacity:C,E,b,R,bias,axis,cos,weights,peakFloor,gradient,cones=[]},coneUnit=1000){
 const m=C.length,n=E[0].length
 const I=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>+(i===j)))
 const diag=I.slice(0,m)
 const P=csc(I.map((row,i)=>row.map(x=>2*x*(weights?.[i]??+(i<m)))))
 const eq=E.map(r=>r.slice()),rhs=b.slice()
 const M=[...eq,...diag,...diag.map(r=>r.map(x=>-x))]
 rhs.push(...Array(m).fill(1),...Array(m).fill(0))
 if(peakFloor)for(let i=0;i<m;i++){
  const row=diag[i].slice()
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
  if(!(bound>=0)||B.length!==A.length||A.some(t=>t.length!==n))throw Error('contact cone')
  M.push(L?L.map(v=>-v):Array(n).fill(0),...A.map(t=>t.map(v=>-v)))
  rhs.push(bound,...B)
 }
 const r=solve(...P,linear,...csc(M),new Float64Array(rhs),n,M.length,
 JSON.stringify({zero:E.length,nonneg:peakFloor?3*m:2*m,soc:[...(axis?[4]:[]),...cones.map(c=>1+c.bias.length)],exp:0,power:[]}),
 JSON.stringify({verbose:false,max_iter:200,time_limit:1e10,tol_gap_abs:1e-8,tol_gap_rel:1e-8}))
 if(r.status!=='optimal')return {status:r.status}
 const x=Array.from(r.x)
 const reaction=R.map((row,i)=>dot(row,x)+bias[i])
 return {y:C.map((c,i)=>Math.min(1,Math.max(0,x[i]))*c),x,reaction,reactionN:Math.hypot(...reaction)}
}
