import atlas from './vertebral.json' with {type:'json'}
import {gravity,bodyProfile} from './mass.js'
import {pressureTarget} from './spine.js'
import {recruitStatic} from '../../../packages/engine/static-recruit.js'

const rad=Math.PI/180, names=['L5/S1','L4/L5','T12/L1','T8/T9']
const {groups,caps,data}=atlas
// 100 kg neutral conventional reference at <=80% minimax utilization.
// Multipliers rounded up to half-steps, frozen across poses. See experiments/recruit.
import {archivedCapacity as backScale} from '../../legacy/v71.js'
const defaultCost=caps.map(c=>Math.sqrt(1000*c))
const dot=(a,b)=>a.reduce((v,x,i)=>v+x*b[i],0)
// Interpolate geometry only. Each section stores local origin, frame angle,
// superior trunk mass and its first moments, relative to the hip midpoint.
export function vertebralPose(pelvis,lumbar,thoracic){
 const l=Math.max(0,Math.min(10,(lumbar/rad+4)/4)),t=Math.max(0,Math.min(3,thoracic/rad/6))
 const i=Math.min(9,Math.floor(l)),j=Math.min(2,Math.floor(t)),u=l-i,v=t-j
 const [a,b,c,d]=[0,1,4,5].map(k=>data[i*4+j+k])
 const get=k=>(1-u)*((1-v)*a[k]+v*b[k])+u*((1-v)*c[k]+v*d[k])
 const cos=Math.cos(pelvis),sin=Math.sin(pelvis)
 const horizontal=k=>cos*get(k)+sin*get(k+1)
 return {pelvis,get,horizontal,z:horizontal(4)/get(3),y:(cos*get(5)-sin*get(4))/get(3),
  limited:l!==(lumbar/rad+4)/4||t!==thoracic/rad/6}
}

// All four moment equations and eight force equations share one vector of
// bilateral tensions. No muscle is fitted separately at successive cuts.
export function sectionProblem(g,air){
 const {get,horizontal,pelvis}=g.spine
 const L=(g.flex?.lumbar??0)/40,T=(g.flex?.thoracic??0)/30
 const first=g.contact.carried*(g.bar.z-g.hip.z)+bodyProfile.arms*(g.contact.body[2][1].z-g.hip.z)
 const rows=names.map((name,i)=>{
  const k=6*i,local=get(k+2),angle=pelvis+local,cos=Math.cos(local),sin=Math.sin(local)
  const kg=g.contact.carried+bodyProfile.arms+get(k+3)
  const moment=gravity*(first+horizontal(k+4)-kg*horizontal(k))
  const passive=[65,60,38,25][i]*[L,L,(L+T)/2,T][i]**2.4
  const lift=air.pressure*10*Math.PI*[1,.85,.45,0][i],pressure=lift*.04251
  const arms=[],anterior=[],superior=[]
  groups.forEach((_,m)=>{
   const pos=24+12*m+3*i,x=get(pos+1),y=get(pos+2)
   arms.push(get(pos))
   anterior.push(cos*x-sin*y)
   superior.push(sin*x+cos*y)
  })
  return {name,angle,arms,anterior,superior,moment,pressure,passive,lift,tension:passive/.045,
   active:moment-pressure-passive,gravityShear:kg*gravity*Math.sin(angle),gravityCompression:kg*gravity*Math.cos(angle)}
 })
 const floor=caps.map((c,i)=>groups[i]>=2?c*.2*air.wall:0)
 // A positive lower bound for each lumbar extensor also imposes a
 // lower bound on the sum of F*r²/length (active stiffness proxy).
 // The gain is a sensitivity-tested assumption, not measured EMG.
 for(const row of rows.slice(0,2)){
  const crossing=row.arms.map((arm,j)=>(groups[j]===0||groups[j]===5)&&arm>0?arm:0)
  const minimum=.5*Math.max(0,row.active)/dot(crossing,caps)
  crossing.forEach((arm,j)=>{if(arm)floor[j]=Math.max(floor[j],minimum*caps[j])})
 }
 return {rows,floor}
}

export function jointSolve(rows,floor,solver,bound,profile){
 const caps=profile?.caps??atlas.caps,costScale=profile?.cost??defaultCost
 const count=rows.length
 const n=caps.length
 bound*=backScale
 if(floor.some((x,i)=>x>caps[i]*bound))return null
 const capacity=caps.map((c,i)=>bound===Infinity?(profile?32:4)*c:Math.max(0,c*bound-floor[i]))
 const matrix=rows.map(r=>r.arms).concat(rows.map(r=>r.superior),rows.map(r=>r.anterior))
 const rhs=rows.map(r=>r.active).concat(rows.map(r=>r.gravityCompression+r.tension-r.lift),rows.map(r=>-r.gravityShear))
 if(solver?.joint){
  const E=matrix.map((row,i)=>{
   const a=row.map((x,j)=>x*capacity[j]/(i<count?100:1000))
   return a.concat(Array.from({length:count*2},(_,j)=>i===count+j?(i<count*2?1:-1):0))
  })
  const b=rhs.map((x,i)=>(x-dot(matrix[i],floor))/(i<count?100:1000))
  const weights=capacity.map((c,i)=>(c/costScale[i])**2).concat(Array(count*2).fill(0))
  const r=solver.joint({capacity,E,b,R:[],bias:[],weights})
  if(r?.x&&(bound!==Infinity||Math.max(...r.x.slice(0,n))<.99999)){
   const forces=r.y.map((v,i)=>v+floor[i]),loads=r.x.slice(n).map(v=>v*1000)
   const err=matrix.map((row,i)=>dot(row,forces)+(i<count?0:loads[i-count]*(i<count*2?1:-1))-rhs[i])
   if(err.every(e=>Math.abs(e)<1e-5))return {forces,loads,engine:'Clarabel WASM'}
  }
 }
 // Schur elimination: reaction components have zero cost and no bounds.
 // For bounded cases the lower-bound shift must keep the same objective.
 const arms=caps.map((_,i)=>rows.map(r=>r.arms[i]))
 const r=recruitStatic(arms,costScale,floor,rows.map(r=>r.active),bound===Infinity,undefined,
  bound===Infinity?undefined:capacity.map((c,i)=>c/costScale[i]))
 if(!r.y)return null
 const forces=r.y.map((x,i)=>x+floor[i])
 const loads=matrix.slice(count).map((row,j)=>(rhs[j+count]-dot(row,forces))*(j<count?1:-1))
 return {forces,loads,engine:'JS'}
}

export function solveSections(g,pressure,solver,bound=1,match=true){
 const air=pressureTarget(pressure),{rows,floor}=sectionProblem(g,air)
 const result=jointSolve(rows,floor,solver,bound)
 // An infeasible fixed-strength experiment still reports the required load,
 // clearly marked as exceeding capacity. Never replace with neutral values.
 const solved=result??jointSolve(rows,floor,solver,Infinity)
 if(!solved)throw Error('胸腰椎平衡未收敛')
 const {forces,loads,engine}=solved
 const totals=Array(6).fill(0)
 groups.forEach((group,i)=>totals[group]+=forces[i]/2)
 const discs=rows.map(({arms,anterior,superior,...r},i)=>{
  const compression=loads[i],shear=loads[4+i],muscleShear=dot(anterior,forces)
  const muscleCompression=-dot(superior,forces)
  const byGroup=coeff=>forces.reduce((out,f,j)=>{
    out[groups[j]]+=f*coeff[j]
    return out
   },Array(6).fill(0))
  return {...r,muscleMoments:byGroup(arms),shearByGroup:byGroup(anterior),compression,shear,muscleShear,muscleCompression,
   residualNm:dot(arms,forces)-r.active,
   residualN:Math.hypot(shear-r.gravityShear-muscleShear,compression-r.gravityCompression-muscleCompression-r.tension+r.lift)}
 })
 return {discs,air,engine,exceeded:!result&&!match,scaled:!result&&match,bundleForces:forces,forces:totals,
  lumbar:discs[0].moment,thoracic:discs[3].moment,limitedBack:g.spine.limited,
  lumbarDeg:g.flex?.lumbar??0,thoracicDeg:g.flex?.thoracic??0,
  drive:Math.max(...forces.map((x,i)=>x/(backScale*caps[i]))),residual:Math.max(...discs.map(d=>Math.abs(d.residualNm)))}
}
