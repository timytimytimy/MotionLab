import {solve} from '../../../../vendor/opensim/clarabel.mjs'
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0)
const diag=Array.from({length:33},(_,i)=>Array.from({length:41},(_,j)=>+(i===j)))
function csc(M){
 const p=[0],idx=[],v=[]
 for(let j=0;j<M[0].length;j++){
  for(let i=0;i<M.length;i++)if(M[i][j]!==0){idx.push(i);v.push(M[i][j])}
  p.push(v.length)
 }
 return [new Uint32Array(p),new Uint32Array(idx),new Float64Array(v)]
}
const P=csc([...diag.map(r=>r.map(x=>2*x)),...Array(8).fill(Array(41).fill(0))])
export function recruit({capacity:C,E,b,R,bias,axis,cos,elbowScale},coneUnit=1000){
 const eq=E.map(r=>r.slice()),rhs=b.slice()
 const M=[...eq,...diag,...diag.map(r=>r.map(x=>-x))]
 rhs.push(...Array(33).fill(1),...Array(33).fill(0))
 for(const w of [axis,[cos,0,0],[0,cos,0],[0,0,cos]]){
  M.push(R[0].slice(0,41).map((_,j)=>-(R[0][j]*w[0]+R[1][j]*w[1]+R[2][j]*w[2])/coneUnit))
  rhs.push(dot(w,bias)/coneUnit)
 }
 const r=solve(...P,new Float64Array(41),...csc(M),new Float64Array(rhs),41,M.length,
 JSON.stringify({zero:E.length,nonneg:66,soc:[4],exp:0,power:[]}),
 JSON.stringify({verbose:false,max_iter:200,time_limit:1e10,tol_gap_abs:1e-8,tol_gap_rel:1e-8}))
 if(r.status!=='optimal')return {status:r.status}
 const x=Array.from(r.x)
 const reaction=R.map((row,i)=>dot(row,x)+bias[i])
 return {y:C.map((c,i)=>Math.min(1,Math.max(0,x[i]))*c),x,elbow:x[39]*elbowScale,gh:Math.hypot(...reaction)}
}
