import {archivedCapacity} from '../../legacy/v71.js'
import {physics} from '../../biomechanics/human/physical.js'
import {canMatch,capacityOptions,recruitMuscles} from '../../biomechanics/human/recruitment.js'
import {resolveLoads} from '../../simulation/kernel.js'
import {bundles,groups,problem} from '../../biomechanics/human/leg/index.js'
export {bundles,groups,problem,properties} from '../../biomechanics/human/leg/index.js'

export function solveLeg(input,options={},side='l'){
 const {arms,capacity,passive,demand,limited}=input
 const {power=1,region='glute',limit=100,limb='both'}=options
 const affected=limit<100&&(limb==='both'||limb===side)?groups.find(g=>g.id===region).indices:[]
 const caps=capacity.map((v,i)=>v*archivedCapacity*power*(affected.includes(i)?limit/100:1))
 // Exhaust the calibrated feasible set before permitting load matching.
 const run=match=>recruitMuscles({arms,capacity:caps,passive,demand,match,q:input.q,optimizer:options.optimizer})
 let result=run(false)
 if(result.error&&canMatch(options))result=run(true)
 if(result.error)return {...result,limited,hipExtrapolated:input.hipExtrapolated}
 const sums=groups.map(g=>g.indices.reduce((sum,i)=>sum+result.y[i],0))
 const gain=Math.max(1,...result.x)
 const hipMoments=input.pull?groups.map(g=>g.indices.reduce((sum,i)=>sum-arms[i][0]*(result.y[i]+passive[i]),0)):undefined
 return {...result,hipMoments,passive,sums,limited,hipExtrapolated:input.hipExtrapolated,gain,x:result.x.map(v=>v/gain)}
}
// A shared normalization for both legs and both poses. This changes only
// activation fractions; all active forces, relative limitations and moments stay fixed.
export function matchStrength(...legs){
 const gain=Math.max(1,...legs.map(r=>r.gain??1))
 for(const r of legs)if(r.x&&r.gain!==gain){
  r.x=r.x.map(v=>v*r.gain/gain)
  r.gain=gain
 }
 return gain
}
export function recruitLegs(frame,p,options){
 const results={}
 for(const s of ['l','r'])results[s]=solveLeg(problem(frame.simulation.chains[s],frame.metrics,frame.toe,s),options,s)
 matchStrength(results.l,results.r)
 return {...results,error:results.l.error||results.r.error,method:'opensim-rlu-4d-static'}
}
export function atGeometry(g,metrics,side,options){
 return solveLeg(problem(resolveLoads(g.loads[side]),metrics,g.toe,side),options,side)
}

export function readExtra({recruitment={}}){
 const {power=1,region='glute',limit=100,limb='both'}=recruitment
 if(!Number.isInteger(power*10)||power<.8||power>2||!groups.some(g=>g.id===region)||
    !Number.isInteger(limit)||limit<40||limit>100||!['both','l','r'].includes(limb))
   throw Error('下肢力量或发力参数无效')
 return {power,region,limit,limb,...capacityOptions(recruitment)}
}
