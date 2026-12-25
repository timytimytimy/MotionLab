import {contactCones} from '../../../packages/engine/contact-cone.js'
import {recut} from './inverse.js'
import {assignAxial,grasp} from './grasp.js'
import {physics} from './physical.js'
import {prepareLimb} from './motor-limbs.js'
import {solveSystem} from '../../../packages/engine/system.js'
import {recruitDynamic} from '../../../packages/engine/motor.js'
import {recruit} from '../../../packages/optimizer-clarabel/recruit.js'

// One signed shear along a pair of opposed contacts. Equal and opposite,
// collinear changes keep both the total force and the free moment invariant.
// Force bounds are the original friction pyramid or axial grip bounds.
export function pairRange(inv,hands,cap=physics.gripN){
 const contacts=hands?inv.grip.contacts:inv.contacts
 const select=s=>contacts.filter(c=>c.id===(hands?'hand-':'foot-')+s)
 const l=select('l'),r=select('r')
 if(!l.length||l.length!==r.length)return null
 const shares=l.map((c,i)=>Math.max(0,Math.min(c.forceN[1],r[i].forceN[1])))
 const total=shares.reduce((a,b)=>a+b,0)
 if(total<=1e-4)return null
 let lo=-Infinity,hi=Infinity
 for(const [i,a] of l.entries()){
  const b=r[i]
  if(Math.abs(a.point[1]-b.point[1])+Math.abs(a.point[2]-b.point[2])>1e-8)return null
  shares[i]/=total
  if(shares[i]<=0)continue
  for(const [sign,c] of [[1,a],[-1,b]]){
   const [x,y,z]=c.forceN
   const bound=hands?Math.sqrt(Math.max(0,cap*cap-y*y-z*z)):physics.friction*y-Math.abs(z)
   lo=Math.max(lo,(-bound-sign*x)/shares[i])
   hi=Math.min(hi,(bound-sign*x)/shares[i])
  }
 }
 if(lo>1e-5||hi< -1e-5||hi-lo<1e-4)return null
 return {hands,shares,lo:Math.min(lo,0),hi:Math.max(hi,0),total}
}
export function shiftPair(inv,pair){
 const {hands,shares,change}=pair
 const group=hands?inv.grip.contacts:inv.contacts
 for(const s of ['l','r']){
  const list=group.filter(c=>c.id===(hands?'hand-':'foot-')+s)
  list.forEach((c,j)=>c.forceN[0]+=(s==='l'?1:-1)*shares[j]*change)
 }
}

// Eliminate the paired contact variable by a small constrained recruitment
// solve. Only the affected blocks participate. The chosen forces are then
// applied to the physical contacts and every section is cut again.
export function coupleContact(f,solve,task,history,dt,policy={}){
 if(task.plateSupport)optimize(f,solve,task,history,dt,policy,false)
 if(f.equipment.bar.axialN!==undefined)return
 const inv=f.simulation.inverse
 const load=grasp(inv.grip.contacts)
 if(!load)return
 const mobile=pair=>recut(f,{...inv,grip:{...inv.grip,
  contacts:assignAxial(inv.grip.contacts,load.axialN+pair.change)}})
 optimize(f,mobile,task,history,dt,policy,true)
}
function optimize(f,solve,task,history,dt,policy,hands){
 const inv=f.simulation.inverse
 const pair=pairRange(inv,hands,f.personal.profile.gripN)
 if(!pair)return
 const options={task,activationDynamics:true,power:f.personal.profile.power,unified:true,...policy}
 const blocks=d=>{
  const frame={...f,simulation:{...f.simulation,inverse:d}}
  return ['l','r'].flatMap(s=>{
   const all=prepareLimb(frame,s,options).blocks
   return hands?all.slice(1):all.slice(0,1)
  })
 }
 const base=blocks(inv)
 const probe=pair.hi>=-pair.lo?pair.hi:pair.lo
 const offset=solve({...pair,change:probe})
 if(offset.error)return // Preserve the original feasible contacts and report any recruitment gap.
 const t=base.flatMap(b=>b.target)
 const perturbed=blocks(offset)
 const projection=hands?base.flatMap((b,i)=>{
  if(!b.contact)return []
  const start=base.slice(0,i).reduce((a,r)=>a+r.ids.length,0)
  return [{rows:b.ids.map((_,j)=>j+start),projection:b.contact,
   delta:perturbed[i].contact.map((r,j)=>(r.offset-b.contact[j].offset)/probe)}]
 }):[]
 const slope=perturbed.flatMap(b=>b.target).map((v,i)=>(v-t[i])/probe)
 // A ground reaction inferred from kinematics is an upper bound. While
 // the plates touch, some of the weight can still be in the hands.
 const plate=!hands&&!f.contact.measured?inv.plate.forceN[1]:0
 const suspended=plate>.01?solve({...pair,change:0,preload:plate}):null
 const lift=suspended&&!suspended.error?blocks(suspended).flatMap(b=>b.target).map((v,i)=>v-t[i]):null
 const ids=base.flatMap(b=>b.ids)
 const indices=history&&ids.map(k=>history.ids.indexOf(k))
 const prev=history&&{ids,lengths:indices.map(i=>history.lengths?.[i]),a:indices.map(i=>history.a[i]),fatigue:indices.map(i=>history.fatigue[i])}
 let change=0,preload=0
 function coupled(problem,h,dt,o){
  return recruitDynamic({recruit:qp,rates:{}},problem,h,dt,{...o,fatigue:false})
 }
 function qp(problem){
  const n=problem.capacity.length
  const limits=[pair.hi,pair.lo]
  const caps=limits.map(Math.abs)
  const weights=limits.map(x=>hands?(x/f.personal.profile.gripN)**2:(x/(.1*pair.total))**2+1e-8)
  const exact=hands&&n===problem.E[0].length
  if(lift){
   caps.push(plate)
   weights.push((plate/(.05*f.equipment.bar.massKg*9.81))**2)
  }
  // Select the smallest departure from the minimum-moment split that
  // allows muscle equilibrium and simultaneous bilateral socket contact.
  // The next full solve selects actual tensions at that contact split.
  const insert=(a,b)=>[...a.slice(0,n),...b,...a.slice(n)]
  const solution=recruit({...problem,
   E:problem.E.map((a,i)=>insert(a,limits.map(x=>-x*slope[i]/100).concat(lift?[-lift[i]/100]:[]))),
   capacity:[...problem.capacity,...caps],
   weights:insert(exact?problem.weights.map(()=>0):problem.weights,weights),
   cones:exact?projection.flatMap(c=>contactCones(c,problem.capacity,problem.fixed,
     limits.map(x=>c.delta.map(a=>a*x)))):[],
   gradient:insert(exact?problem.gradient.map(()=>0):problem.gradient,caps.map(()=>0))})
  if(solution.y){
   change=solution.y[n]-solution.y[n+1]
   if(lift)preload=solution.y[n+2]
   solution.y.length=n
  }
  return solution
 }
 solveSystem(base,coupled,prev,dt,options)
 const adjusted=solve({...pair,change,preload})
 if(adjusted.error)return
 const peak=d=>Math.max(...d.grip.contacts.filter(c=>c.id.startsWith('hand-')).map(c=>Math.hypot(...c.forceN)))
 if(peak(adjusted)>Math.max(f.personal.profile.gripN,peak(inv))+physics.forceToleranceN)return
 if(hands)adjusted.grip.paired={...pair,change}
 else adjusted.paired={...pair,change,preload}
 f.simulation.inverse=adjusted
}
