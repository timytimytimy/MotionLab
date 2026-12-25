import {analyzeTrial} from './trial.js'
import {compileTrial} from './contract.js'
import {seedModel} from '../biomechanics/human/forward-seed.js'
import {simulate} from '../../packages/backend-mujoco/index.js'
import {reflex} from '../../packages/engine/reflex.js'

export function staticSeed(motion,trial,index){
 const {task}=compileTrial(motion,trial)
 const pose=trial.frames[index]
 if(!pose)throw RangeError('未选定初始姿态')
 const held={...trial,frames:[0,.04,.08].map(seconds=>({...pose,seconds}))}
 const f=analyzeTrial(motion,held).next().value
 const seed=seedModel(f,task,held)
 return {...seed,preloadSeconds:seed.full?.06:0}
}
export function perturb(mj,seed,loss,feedback=true,record){
 const {xml,axes,paths,full,object,grip}=seed
 const offset=full?6:0,q0=full?7:0
 let peak=0,released=false,max=0
 return simulate(mj,xml,{period:.02,duration:.3,settle:seed.preloadSeconds??0,bind(m,d,dt){
  if(m.nv!==axes.length+2*offset||object<=0)throw Error('动力学拓扑错误')
  const advance=reflex(axes,paths,dt,loss,feedback)
  const start=Math.round((seed.preloadSeconds??0)/dt)
  const initial=axes.map(a=>a.terms.reduce((s,t)=>s+t.active+t.passive,a.external))
  let origin
  let loads
  return {apply(d,i){
   // Two breakable point constraints. Inspect the preceding step's three
   // equality rows for each palm before contact rows. Release on overload.
   if(full&&i>-start&&!released){
    const l=Math.hypot(...d.efc_force.slice(0,3)),r=Math.hypot(...d.efc_force.slice(3,6))
    peak=Math.max(peak,l,r)
    if(peak>grip){released=true;d.eq_active.fill(0)}
   }
   const q=d.qpos.subarray(q0,q0+axes.length),v=d.qvel.subarray(offset,offset+axes.length)
   // Enter the loaded equilibrium gradually. Keep contact constraints
   // and the grip break test active throughout the initialization.
   if(i<0){
    const w=(1+Math.cos(Math.PI*i/start))/2
    for(let j=1;j<m.nbody;j++)d.xfrc_applied[j*6+1]=(w-1)*m.body_mass[j]*m.opt.gravity[1]
    d.qfrc_applied.set(initial.map(v=>w*v),offset)
    max=Math.max(max,...q.map(Math.abs))
    return
   }
   if(!i)d.xfrc_applied.fill(0)
   loads=advance(i,q,v)
   if(!loads.torque.every(Number.isFinite))throw Error("控制力矩 "+i+" "+loads.torque)
   d.qfrc_applied.set(loads.torque,offset)
   max=Math.max(max,...q.map(Math.abs))
   if(record)record(Array.from(d.qfrc_applied),released)
  },sample(d,time){
   origin??=Array.from(d.xpos.slice(object*3,object*3+3))
   const delta=origin.map((x,j)=>d.xpos[object*3+j]-x)
   return {time,delta,peak,released,max,contacts:d.ncon,force:loads.force,
    angles:Object.fromEntries(axes.map(({name},j)=>[name,d.qpos[q0+j]]))}
  }}
 }})
}
export function forwardExperiment(mj,{motionId,task,trial,index,loss}){
 const seed=staticSeed({id:motionId,task},trial,index)
 return {unmet:seed.unmet,base:perturb(mj,seed,0),loss:perturb(mj,seed,loss),open:perturb(mj,seed,loss,false)}
}
