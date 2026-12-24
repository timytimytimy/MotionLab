import {recruitmentStats} from '../engine/recruitment.js'
import {recruit} from './recruit.js'
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0), norm=v=>Math.hypot(...v),unit=v=>mul(v,1/norm(v))
const mul=(a,s)=>a.map(v=>v*s),sub=(a,b)=>a.map((v,i)=>v-b[i]),add=(a,b)=>a.map((v,i)=>v+b[i])
const list=(n,f)=>Array.from({length:n},(_,i)=>f(i))
// Pivoted, twice orthogonalized row basis. Carry b through identical row operations.
function factor(M){
 const E=[],steps=[],rows=M.map((r,j)=>({r,j}))
 let max=0
 while(rows.length){
  rows.sort((a,b)=>dot(b.r,b.r)-dot(a.r,a.r))
  const {r,j}=rows.shift(),n=norm(r)
  if(!E.length)max=n
  if(!n||n<max*1e-8)break
  const p=mul(r,1/n),updates=[]
  E.push(p);steps.push({j,n,updates})
  for(const row of rows)for(let k=0;k<2;k++){
   const h=dot(row.r,p);row.r=sub(row.r,mul(p,h));updates.push([row.j,h])
  }
 }
 if(!E.length)throw Error('rank '+E.length)
 // Repeat exactly the same operations on each new load vector.
 return rhs=>({E,b:steps.map(({j,n,updates})=>{
  const z=rhs[j]/n
  for(const [i,h] of updates)rhs[i]-=h*z
  return z
 })})
}
export function cachedEquilibrium({muscles,coordinates,controls,reaction,expectedRank},call,read){
 const m=muscles.length,n=coordinates.length,width=n+(reaction?3:0)
 const factors=new WeakMap()
 // Cached systems are valid only at one fixed pose. Loads enter affinely.
 return function equilibrate({capacity,zero,rows,axis,cos},weights,native=false){
  if(!factors.has(rows))factors.set(rows,factor(rows.slice(0,n)))
  const eq=factors.get(rows)(mul(zero.slice(0,n),-1))
  if(expectedRank&&eq.E.length!==expectedRank)throw Error('Unexpected equilibrium rank')
  const problem={...eq,capacity,R:rows.slice(n),bias:zero.slice(n),axis,cos,weights}
  let error='unknown'
  for(const unit of [1000,100,10000,10,1,500,5000]){
   const r=recruit(problem,unit)
   if(!r.x){
    if(unit===1000&&!['unknown','numerical_error'].includes(r.status))return {error:r.status}
    if(error!=='replay')error=r.status
    continue
   }
   if(native)call(4,r.x)
   const check=native?read(0,width):rows.map((row,i)=>zero[i]+dot(row,r.x))
   const accel=Math.max(...check.slice(0,n).map(Math.abs)),force=check.slice(n)
   const violation=axis?norm(force)*cos-dot(force,axis):0
   if(![...r.x,...r.y,accel,violation,r.reactionN].every(Number.isFinite)||accel>.01||violation>1e-4||
      !(norm(sub(force,r.reaction))<=.01)||r.x.slice(0,m).some(x=>x< -1e-6||x>1+1e-6)){
    error='replay';continue
   }
   return {...r,stats:recruitmentStats(r.x,m),accel,cone:violation,controls:Object.fromEntries(controls.map((k,i)=>[k,r.x[m+i]]))}
  }
  return {error}
 }
}
