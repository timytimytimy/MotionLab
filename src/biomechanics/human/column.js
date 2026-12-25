import {archivedCapacity} from '../../legacy/v71.js'
import {girdle,inertialWrench,discSection} from './section-load.js'
// SI, sagittal. Compression positive, anterior shear positive on the lower segment.
import atlas from './column.json' with {type:'json'}
import {jointSolve} from './vertebral.js'
import {pressureTarget} from './spine.js'
import {recruitStatic} from '../../../packages/engine/static-recruit.js'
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
 const energyJ=k*(j<5?8:2.5)*rad*(4.5*toe**4+11*f**3+4*f*f)
 return {ligament,fascia,muscle,disc,passive,tension,tangent,energyJ}
}

export const stress=discSection

// Recover individual segment COMs from successive superior first moments.
export function sectionMasses(g){
 const get=sample(g),c=Math.cos(g.spine.pelvis),s=Math.sin(g.spine.pelvis)
 return levels.map((_,i)=>{
  const diff=k=>get(i*6+k)-(i===16?0:get(i*6+6+k))
  const m=diff(3),x=diff(4)/m,y=diff(5)/m
  return {m,now:[g.hip.z+c*x+s*y,g.hip.y+c*y-s*x]}
 })
}

function minimum(rows,floor,solver){
 if(!solver?.joint)return null
 // Epigraph LP. A large envelope bounds numerical scale only.
 const capacity=caps.map(c=>c*32)
 const E=rows.map(r=>r.arms.map((a,j)=>a*capacity[j]/100).concat(0))
 const b=rows.map(r=>(r.active-dot(r.arms,floor))/100)
 const result=solver.joint({E,b,capacity,weights:Array(caps.length+1).fill(0),
  R:[],bias:[],peakFloor:floor.map((v,i)=>v/capacity[i])})
 if(!result?.x)return null
 const forces=result.y.map((x,i)=>x+floor[i])
 if(rows.some(r=>Math.abs(dot(r.arms,forces)-r.active)>1e-4))return null
 return result.x.at(-1)*32/archivedCapacity
}

export function sample(g){
 const p=g.spine.pelvis,L=g.flex?.lumbar??0,T=g.flex?.thoracic??0
 const l=Math.min(10,Math.max(0,((g.pitch-p)/rad+L+4)/4)),t=Math.min(3,Math.max(0,T/6))
 const i=Math.min(9,Math.floor(l)),j=Math.min(2,Math.floor(t)),u=l-i,v=t-j
 const [a,b,c,d]=[0,1,4,5].map(k=>data[4*i+j+k])
 const read=k=>(1-u)*((1-v)*a[k]+v*b[k])+u*((1-v)*c[k]+v*d[k])
 read.interpolate=(table,value)=>{
  const [p,q,r,s]=[0,1,4,5].map(k=>value(table[4*i+j+k]))
  return (1-u)*((1-v)*p+v*q)+u*((1-v)*r+v*s)
 }
 return read
}

export function columnProblem(g,air){
 const get=sample(g),p=g.spine.pelvis,L=g.flex?.lumbar??0,T=g.flex?.thoracic??0
 const horizontal=i=>Math.cos(p)*get(i)+Math.sin(p)*get(i+1)
 const vertical=i=>Math.cos(p)*get(i+1)-Math.sin(p)*get(i)
 const arm=g.contact.body[2][1].z-g.hip.z,bar=g.bar.z-g.hip.z,load=g.contact.carried
 const shoulder=[(arm-.45*bar)/.55,(g.contact.body[2][1].y-.45*g.bar.y)/.55-g.hip.y]
 const cuts=levels.map((_,i)=>[horizontal(6*i),vertical(6*i)])
 const transfer=girdle(cuts,shoulder,(load+7.41)*9.81,
   9.81*(load*(bar-shoulder[0])+7.41*(arm-shoulder[0])),g.spread)
 const rows=levels.map((name,i)=>{
  const k=6*i,local=get(k+2),angle=p+local,x=horizontal(k),cos=Math.cos(local),sin=Math.sin(local)
  const parts=tissue(i,L,T)
  // Distributed shoulder girdle transfer across the upper thorax.
  const {force,couple,share:tap}=transfer[i],kg=get(k+3)+force/9.81
  const gravityMoment=9.81*(horizontal(k+4)-get(k+3)*x)+force*(shoulder[0]-x)+couple
  // Local rotation test with a rigid superior free body carrying vertical loads.
  const y=vertical(k)
  const gravityK=9.81*(vertical(k+4)-get(k+3)*y+tap*(load*(g.bar.y-g.hip.y-y)+7.41*(g.contact.body[2][1].y-g.hip.y-y)))
  const dynamic=g.particles?inertialWrench([g.hip.z+x,g.hip.y+y],g.particles.slice(i),g.dt):null
  const inertia=dynamic?.moment??0
  const down=kg*9.81+(dynamic?.down??0),back=dynamic?.back??0
  const moment=gravityMoment+inertia
  const lift=air.pressure*10*Math.PI*clamp(1-i/9),pressure=lift*.04251
  const arms=[],anterior=[],superior=[]
  for(let m=0;m<caps.length;m++){
   const z=102+51*m+3*i,a=get(z+1),b=get(z+2)
   arms.push(get(z));anterior.push(cos*a-sin*b);superior.push(sin*a+cos*b)
  }
  return {name,angle,arms,anterior,superior,moment,gravityMoment,gravityK,inertia,pressure,lift,...parts,
   active:moment-pressure-parts.passive,transferN:force,transferNm:couple,gravityShear:down*Math.sin(angle)-back*Math.cos(angle),gravityCompression:down*Math.cos(angle)+back*Math.sin(angle)}
 })
 const wall=g.event?.wall??air.wall
 const floor=caps.map((c,i)=>groups[i]>=2&&groups[i]<=4?c*.2*wall:0)
 for(const r of rows.slice(0,5)){
  const ext=r.arms.map((a,i)=>(groups[i]===0||groups[i]===5)&&a>0?a:0)
  const base=(.25+.35*wall)*Math.max(0,r.active)/dot(ext,caps)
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
 const minPower=minimum(rows,floor,solver)
 const limited=minPower!=null&&minPower>bound+1e-6
 const result=limited?null:jointSolve(rows,floor,solver,bound,profile)
 const attempt=result??(minPower!=null?jointSolve(rows,floor,solver,minPower*1.002+.00001,profile):null)??jointSolve(rows,floor,solver,Infinity,profile)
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
   stress:stress(i,compression,r.disc,(i<5?(g.flex?.lumbar??0)/5:(g.flex?.thoracic??0)/12)*rad),activeK,pressureK,stiffness,
   margin:stiffness-r.gravityK,
   fraction:r.moment>1?r.passive/r.moment:null}
 })
 const residual=Math.max(...all.map(r=>Math.abs(r.residualNm)))
 const ratios=forces.map((f,i)=>f/(archivedCapacity*caps[i]))
 const peakBundle=ratios.indexOf(Math.max(...ratios))
 return {all,minPower,peakBundle,peakGroup:groups[peakBundle],discs:[0,1,5,9].map(i=>all[i]),forces:grouped(),bundleForces:forces,air,engine,
  exceeded:!attempt||(!result&&!match),scaled:!!attempt&&!result&&match,unbalanced:!attempt,residual,
  drive:Math.max(...forces.map((f,i)=>f/(archivedCapacity*caps[i]))),lumbar:all[0].moment,thoracic:all[9].moment,
  limitedBack:g.spine.limited,lumbarDeg:g.flex?.lumbar??0,thoracicDeg:g.flex?.thoracic??0,event:g.event}
}
