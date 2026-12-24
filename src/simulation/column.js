// SI, sagittal. Compression positive, anterior shear positive on the lower segment.
import atlas from './column.json' with {type:'json'}
import {jointSolve} from './vertebral.js'
import {pressureTarget} from './spine.js'
import {recruitStatic} from './static-recruit.js'
const {groups,caps,data}=atlas
const profile={caps,cost:caps.map(c=>Math.sqrt(1000*c))}
const rad=Math.PI/180,clamp=x=>Math.max(0,Math.min(1,x))
const dot=(a,b)=>a.reduce((s,f,j)=>s+f*b[j],0)
export const levels=['L5/S1','L4/L5','L3/L4','L2/L3','L1/L2','T12/L1',
 ...Array.from({length:11},(_,i)=>'T'+(11-i)+'/T'+(12-i))]

// Passive moments and their local tangent, relative to the moving neutral.
// Separate equivalent posterior tension lines and a disc bending couple.
export function tissue(j,L,T){
 const f=j<5?L/40:T/30,k=j<5?1-.05*j:.55*(17-j)/12
 const toe=Math.max(0,(f-.25)/.75)
 const ligament=24*k*toe**3,fascia=13*k*f*f,muscle=20*k*f*f,disc=8*k*f
 const passive=ligament+fascia+muscle+disc
 const tension=ligament/.035+fascia/.065+muscle/.05
 const tangent=k*(96*toe**2+66*f+8)/((j<5?8:2.5)*rad)
 return {ligament,fascia,muscle,disc,passive,tension,tangent}
}

// Homogeneous elliptical section. MPa = N/mm². Regional means use the
// centroid of each half ellipse. A negative value denotes tensile stress.
export function stress(j,compression,couple){
 const a=24-10*j/16,b=17-7*j/16,area=Math.PI*a*b
 const mean=compression/area,edge=couple*1000*4/(area*b)
 const slope=edge*4/(3*Math.PI)
 return {mean,front:mean+slope,rear:mean-slope,area,edge}
}

function sample(g){
 const p=g.spine.pelvis,L=g.flex?.lumbar??0,T=g.flex?.thoracic??0
 const l=Math.min(10,Math.max(0,((g.pitch-p)/rad+L+4)/4)),t=Math.min(3,Math.max(0,T/6))
 const i=Math.min(9,Math.floor(l)),j=Math.min(2,Math.floor(t)),u=l-i,v=t-j
 const [a,b,c,d]=[0,1,4,5].map(k=>data[4*i+j+k])
 return k=>(1-u)*((1-v)*a[k]+v*b[k])+u*((1-v)*c[k]+v*d[k])
}

export function columnProblem(g,air){
 const get=sample(g),p=g.spine.pelvis,L=g.flex?.lumbar??0,T=g.flex?.thoracic??0
 const horizontal=i=>Math.cos(p)*get(i)+Math.sin(p)*get(i+1)
 const vertical=i=>Math.cos(p)*get(i+1)-Math.sin(p)*get(i)
 const arm=g.contact.body[2][1].z-g.hip.z,bar=g.bar.z-g.hip.z,load=g.contact.carried
 const rows=levels.map((name,i)=>{
  const k=6*i,local=get(k+2),angle=p+local,x=horizontal(k),cos=Math.cos(local),sin=Math.sin(local)
  const parts=tissue(i,L,T)
  // Distributed shoulder girdle transfer across the upper thorax.
  const tap=clamp((16-i)/9),kg=get(k+3)+tap*(load+7.41)
  const gravityMoment=9.81*(horizontal(k+4)-get(k+3)*x+tap*(load*(bar-x)+7.41*(arm-x)))
  // Local rotation test with a rigid superior free body carrying vertical loads.
  const y=vertical(k)
  const gravityK=9.81*(vertical(k+4)-get(k+3)*y+tap*(load*(g.bar.y-g.hip.y-y)+7.41*(g.contact.body[2][1].y-g.hip.y-y)))
  const inertia=(g.event?.inertia??0)*tap
  const moment=gravityMoment+inertia
  const lift=air.pressure*10*Math.PI*clamp(1-i/9),pressure=lift*.04251
  const arms=[],anterior=[],superior=[]
  for(let m=0;m<caps.length;m++){
   const z=102+51*m+3*i,a=get(z+1),b=get(z+2)
   arms.push(get(z));anterior.push(cos*a-sin*b);superior.push(sin*a+cos*b)
  }
  return {name,angle,arms,anterior,superior,moment,gravityMoment,gravityK,inertia,pressure,lift,...parts,
   active:moment-pressure-parts.passive,gravityShear:kg*9.81*Math.sin(angle),gravityCompression:kg*9.81*Math.cos(angle)}
 })
 const floor=caps.map((c,i)=>groups[i]>=2&&groups[i]<=4?c*.2*air.wall:0)
 for(const r of rows.slice(0,5)){
  const ext=r.arms.map((a,i)=>(groups[i]===0||groups[i]===5)&&a>0?a:0)
  const base=(.25+.35*air.wall)*Math.max(0,r.active)/dot(ext,caps)
  ext.forEach((a,i)=>{if(a)floor[i]=Math.max(floor[i],base*caps[i])})
 }
 return {rows,floor}
}

// For an unsupported posture retain an explicit signed unmatched moment.
// Never attribute a missing moment to a muscle or to ligament tension.
function incomplete(rows,floor){
 const arms=caps.map((_,i)=>rows.map(r=>r.arms[i]))
 for(let i=0;i<rows.length;i++)for(const sign of [1,-1])arms.push(rows.map((_,k)=>i===k?sign:0))
 const extra=2*rows.length
 const r=recruitStatic(arms,profile.cost.concat(Array(extra).fill(1)),floor.concat(Array(extra).fill(0)),rows.map(r=>r.active),true)
 const forces=floor.map((f,i)=>f+(r.y?.[i]??0))
 return {forces,engine:'残差诊断'}
}

export function solveColumn(g,pressure,solver,bound=1,match=true){
 const air=pressureTarget(pressure),{rows,floor}=columnProblem(g,air)
 const result=jointSolve(rows,floor,solver,bound,profile)
 const attempt=result??jointSolve(rows,floor,solver,Infinity,profile)
 const {forces,loads,engine}=attempt??incomplete(rows,floor)
 const grouped=coeff=>forces.reduce((v,f,j)=>{v[groups[j]]+=f*(coeff?.[j]??.5);return v},Array(8).fill(0))
 const all=rows.map(({arms,anterior,superior,...r},i)=>{
  const muscleShear=dot(anterior,forces),muscleCompression=-dot(superior,forces)
  const total=r.gravityCompression+muscleCompression+r.tension-r.lift
  const compression=loads?.[i]??total,shear=loads?.[17+i]??r.gravityShear+muscleShear
  const residualNm=dot(arms,forces)-r.active
  // Short-range stiffness proxy in Nm/rad. Effective lengths are scenarios.
  const activeK=arms.reduce((s,a,k)=>s+5*forces[k]*a*a/[.3,.2,.32,.2,.24,.11,.07,.12][groups[k]],0)
  const pressureK=air.stiffness*.04251**2*clamp(1-i/9)*air.wall
  const stiffness=r.tangent+activeK+pressureK
  return {...r,compression,shear,muscleCompression,muscleShear,muscleMoments:grouped(arms),
   shearByGroup:grouped(anterior),residualNm,residualN:Math.hypot(total-compression,shear-r.gravityShear-muscleShear),
   stress:stress(i,compression,r.disc),activeK,pressureK,stiffness,
   margin:stiffness-r.gravityK,
   fraction:r.moment>1?r.passive/r.moment:null}
 })
 const residual=Math.max(...all.map(r=>Math.abs(r.residualNm)))
 return {all,discs:[0,1,5,9].map(i=>all[i]),forces:grouped(),bundleForces:forces,air,engine,
  exceeded:!attempt||(!result&&!match),scaled:!!attempt&&!result&&match,unbalanced:!attempt,residual,
  drive:Math.max(...forces.map((f,i)=>f/(2.5*caps[i]))),lumbar:all[0].moment,thoracic:all[9].moment,
  limitedBack:g.spine.limited,lumbarDeg:g.flex?.lumbar??0,thoracicDeg:g.flex?.thoracic??0,event:g.event}
}
