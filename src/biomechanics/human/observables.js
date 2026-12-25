import {posteriorReport} from './posterior-report.js'
import {hipReference} from './hip-dynamometry.js'
import {dot,sub,mul,norm,unit} from '../../../packages/engine/motor.js'

// Partition active moments by sign on each conjugate axis. Passive moments
// cannot be counted as antagonist drive. Work lives in a separate ledger.
export function physiology(b){
 const axes={},indices=new Map(b.state.ids.map((v,i)=>[v,i]))
 for(const row of b.ledger){
  if(row.axis==='abdominalWall')continue
  let positive=0,negative=0,min=0,max=0
  for(const term of row.terms){
   positive+=Math.max(0,term.active)
   negative+=Math.max(0,-term.active)
   const {range}=b.actuators,i=indices.get(term.id)
   const x=term.arm*range.min[i],y=x+term.arm*range.span[i]
   min+=Math.min(x,y);max+=Math.max(x,y)
  }
  const cancelled=Math.min(positive,negative)
  axes[row.axis]={positive,negative,cancelled,fraction:positive+negative?2*cancelled/(positive+negative):0,
   min,max,gap:Math.max(0,row.target-max,min-row.target)}
 }
 const fatigue={}
 for(const s of ['l','r','spine'])if(b[s])fatigue[s]=Math.max(0,...b[s].names.map(x=>x.fatigue))
 const hip={}
 for(const s of ['l','r']){
  const row=b.ledger.find(r=>r.axis===s+'.hip')
  if(!row||!b[s]?.q)continue
  hip[s]={net:-row.target,active:row.preload-row.target,dynamic:-axes[row.axis].min,
   pooled:hipReference(b[s].q[0]),test:b[s].hipTest}
 }
 return {axes,fatigue,hip}
}

// Project the proximal-on-distal reaction. A shaft projection is not a
// measured articular surface normal. Keep signed axial force and shear.
export function resolveLoad(force,direction){
 if(norm(direction)<1e-8)return null
 const axis=unit(direction),axial=dot(force,axis)
 const transverse=sub(force,mul(axis,axial)),shear=norm(transverse)
 return {axis,axial,transverse,shear,ratio:axial>0?shear/axial:null}
}

// Exact extrema over all directions within an angular perturbation cone.
// The angle is supplied by the caller, not a population error estimate.
export function axialInterval({axial,shear},deg){
 if(!(Number.isFinite(deg)&&deg>=0&&deg<=180))throw RangeError('axis uncertainty')
 const w=deg*Math.PI/180,r=Math.hypot(axial,shear),a=Math.atan2(shear,axial)
 return [r*Math.cos(Math.min(Math.PI,a+w)),r*Math.cos(Math.max(0,a-w))]
}

export function tissueLoads(f,b){
 const report={}
 for(const s of ['l','r'])if(b[s]){
  const j=b[s].joints,at=k=>f.joints[k+'_'+s].world
  const lines=report[s]={elbow:resolveLoad(j.forearm.reactionN,sub(at('hand'),at('forearm')))}
  if(!j.thigh)continue
  const out=j.upper_arm.socket.axis
  lines.shoulder=resolveLoad(j.upper_arm.reactionN,out)
  lines.shoulder.socket=j.upper_arm.socket
  lines.shoulder.cuffAxial=-dot(j.upper_arm.cuffN,out)
  lines.hip=resolveLoad(j.thigh.reactionN,sub(at('shin'),at('thigh')))
  lines.hip.posterior=posteriorReport(b,s)
  lines.knee=resolveLoad(j.shin.reactionN,sub(at('foot'),at('shin')))
 }
 return report
}
