import {soleOffset} from './sole.js'
import {grasp} from './grasp.js'
import {contactCones} from '../../../packages/engine/contact-cone.js'
import {solveSystem} from '../../../packages/engine/system.js'
import {recruitDynamic,add,sub,mul,cross,norm,unit,dot} from '../../../packages/engine/motor.js'
import {recruit} from '../../../packages/optimizer-clarabel/recruit.js'
import {physics} from './physical.js'
import {recut,transferPlate} from './inverse.js'
import {prepareLimb} from './motor-limbs.js'

const zero=[0,0,0]
const map=(n,fn)=>Array.from({length:n},(_,i)=>fn(i))
const wrench=list=>list.reduce((v,c)=>add(v,[...c.forceN,...add(cross(c.point,c.forceN),c.coupleNm??zero)]),Array(6).fill(0))
const axes=[[1,0,0],[-1,0,0],[0,0,1],[0,0,-1]]
// The forward model already has two transverse pads at each endpoint.
// Keep their full wrench when a centreline footprint cannot recruit.
function space(inv,hands,limit,scale,toe,f,transfer){
 const list=hands?inv.grip.contacts:inv.contacts
 const sites=list.filter(c=>c.id.startsWith(hands?'hand-':'foot-'))
 const basis=[],caps=[],cones=[],weights=[]
 const max=hands?limit:sites.reduce((v,c)=>v+c.forceN[1],0)
 if(!max||!sites.length)return
 const shaft=hands?unit(sub(sites[0].point,sites[1].point)):null
 // A grasp has finite width along the shaft. Two edge resultants share
 // one force budget. Only torsion about the shaft uses the shaft radius.
 const half=physics.handWidth/2*scale
 const offset=site=>hands?mul(shaft,half):soleOffset(site.id,toe,scale)
 const radius=physics.bar.shaft/2
 function variable(site,forceN,coupleNm,weight,patch){
  basis.push({site,forceN,coupleNm,patch})
  weights.push(weight)
 }
 for(const site of sites){
  if(hands){
   for(const patch of [-1,1]){
    for(let i=0;i<3;i++){
     const v=zero.map((_,j)=>i===j?max:0)
     variable(site,v,cross(mul(shaft,half*patch),v),2,patch)
    }
   }
   variable(site,zero,mul(shaft,max*radius),1,0)
   variable(site,zero,zero,1e-7,null) // fraction of force budget at edge +1
  }else for(const patch of [-1,1])for(const [x,,z] of axes){
   const force=mul([x*physics.friction,1,z*physics.friction],max)
   variable(site,force,cross(mul(offset(site),patch),force),1,patch)
   caps.push(max)
  }
 }
 if(hands)for(const site of sites){
  for(const patch of [-1,1]){
   cones.push({bound:patch<0?1:0,bias:zero,
    linear:basis.map(b=>b.site===site&&b.patch===null?patch:0),
    A:zero.map((_,k)=>basis.map(b=>b.site===site&&b.patch===patch?b.forceN[k]/max:0))})
  }
  cones.push({bound:1,bias:[0],A:[basis.map(b=>+(b.site===site&&b.patch===0))]})
 }
 const assign=x=>list.map(c=>{
  if(!sites.includes(c))return c
  const out={...c,forceN:zero,coupleNm:zero}
  out.patches=[-1,1].map(p=>({point:add(c.point,offset(c),p),forceN:zero}))
  basis.forEach(({site,forceN,coupleNm,patch},j)=>{
   if(site!==c)return
   out.forceN=add(out.forceN,forceN,x[j])
   out.coupleNm=add(out.coupleNm,coupleNm,x[j])
   if(patch){
    const edge=out.patches[+(patch>0)]
    edge.forceN=add(edge.forceN,forceN,x[j])
   }
  })
  return out
 })
 // Optimise the inferred preload with the whole sole. Otherwise a
 // centre-line-only solve can unload the plate to balance an ankle
 // moment that a finite contact patch can carry without moving the bar.
 const plate=transfer&&!hands?inv.plate.forceN[1]:0
 if(plate>0){
  variable(inv.plate,[0,-plate,0],zero,(plate/(.05*f.equipment.bar.massKg*physics.gravity))**2,null)
  caps.push(plate)
 }
 const orig=wrench(sites)
 const n=basis.length
 const columns=map(n,j=>map(n,k=>+(k===j)))
 const trial=x=>({...inv,grip:{...inv.grip,...(hands?{contacts:assign(x)}:{})},
  contacts:hands?inv.contacts:assign(x),
  ...(plate>0?transferPlate(f,inv,plate*x.at(-1)):{})})
 const rhs=orig.map(v=>v/max)
 const A=basis.map(({site,forceN,coupleNm})=>wrench([{point:site.point,forceN,coupleNm}]))
 const eq=rhs.map((_,j)=>A.map(col=>col[j]/max))
 return {trial,columns,eq,rhs,constraints:cones,weights,caps}
}
// The first solution may fail because it fixed contact sharing before
// recruitment. Solve all contact components and affected muscles together.
// Preserve the entire external wrench and all measured plate observations.
export function distribute(f,hands,history,dt,options){
 const inv=f.simulation.inverse
 // A grasp already above its envelope has to remain reportable even
 // when the muscle system also lacks force. No infeasible cone on retry.
 if(hands&&inv.grip.contacts.some(c=>c.id.startsWith('hand-')&&
    (gripUse(c).force>f.personal.profile.gripN+1e-5||gripUse(c).twist>f.personal.profile.gripN*physics.bar.shaft/2+1e-5)))return
 const model=space(inv,hands,f.personal.profile.gripN,f.personal.scale.h,f.toe??0,f,options.transferPlate&&!f.contact.measured)
 if(!model)return
 const {trial,columns,eq,rhs,constraints,weights,caps}=model
 if(hands&&f.equipment.bar.axialN!==undefined){
  eq.push(columns.map(x=>grasp(trial(x).grip.contacts).axialN/f.personal.profile.gripN))
  rhs.push(f.equipment.bar.axialN/f.personal.profile.gripN)
 }
 const blocks=d=>{
  const frame={...f,simulation:{...f.simulation,inverse:d}}
  return ['l','r'].flatMap(s=>{
   const all=prepareLimb(frame,s,options).blocks
   return hands?all.slice(1):all.slice(0,1)
  })
 }
 const at=x=>blocks(recut(f,trial(x),true))
 const base=at(columns.map(()=>0)),targets=base.flatMap(b=>b.target)
 const moving=columns.map(at)
 const cols=moving.map(bs=>sub(bs.flatMap(b=>b.target),targets))
 // Each mobile support changes both the external torque target and the
 // contact reaction. Zero-hand base and unit columns use identical frames.
 const bearings=options.bearings?base.flatMap((b,i)=>{
  if(!b.contact)return []
  const offset=base.slice(0,i).reduce((t,o)=>t+o.ids.length,0)
  return [{rows:b.ids.map((_,j)=>j+offset),projection:b.contact,reserveN:b.reserveN,
   delta:moving.map(bs=>bs[i].contact.map((r,j)=>r.offset-b.contact[j].offset))}]
 }):[]
 const ids=base.flatMap(b=>b.ids),indices=history&&ids.map(k=>history.ids.indexOf(k))
 const prev=history&&{ids,lengths:indices.map(i=>history.lengths?.[i]),a:indices.map(i=>history.a[i]),fatigue:indices.map(i=>history.fatigue[i])}
 let candidate
 function qp(p){
  const n=p.capacity.length,extra=p.E[0].length-n
  const insert=(a,b)=>[...a.slice(0,n),...b,...a.slice(n)]
  const pad=row=>[...Array(n).fill(0),...row,...Array(extra).fill(0)]
  const supports=constraints.map(c=>({...c,linear:c.linear&&pad(c.linear),A:c.A.map(pad)}))
  const physical=supports.length
  for(const c of bearings)supports.push(...contactCones({...c,reserveN:0},p.capacity,p.fixed,c.delta,extra))
  // For a partial solution retain the contact constraints during projection.
  // Never trade torque slack against a cheaper hand distribution.
  const projection=extra&&bearings.length
  const costs=insert(p.weights,weights)
  const problem={...p,capacity:p.capacity.concat(caps),
   E:[...p.E.map((row,j)=>insert(row,cols.map(x=>-x[j]/100))),...eq.map(pad)],
   b:p.b.concat(rhs),weights:projection?costs.map((v,i)=>+(i>=n+columns.length)):costs,
   gradient:projection?costs.map(()=>0):insert(p.gradient,weights.map(()=>0)),cones:supports}
  let sol=recruit(problem)
  if(!sol.y&&bearings.length){
   const relaxed=supports.slice(0,physical).concat(bearings.flatMap(c=>contactCones(c,p.capacity,p.fixed,c.delta,extra)))
   sol=recruit({...problem,cones:relaxed})
  }
  if(!sol.y&&projection){
   const fallback=recruit({...problem,cones:supports.slice(0,physical)})
   if(fallback.y)fallback.y.length=n
   return fallback
  }
  if(sol.y){
   const x=sol.x.slice(n,n+columns.length)
   candidate=recut(f,trial(x))
   sol.y.length=n
  }
  return sol
 }
 function coupled(problem,h,t,o){
  return recruitDynamic({recruit:qp,rates:{}},problem,h,t,{...o,fatigue:false})
 }
 solveSystem(base,coupled,prev,dt,options)
 if(!candidate||candidate.error)return
 if(candidate.contacts.flatMap(c=>c.patches??[c]).some(c=>c.forceN[1]<-1e-6||Math.abs(c.forceN[0])+Math.abs(c.forceN[2])>physics.friction*c.forceN[1]+1e-5))return
 if(candidate.grip.contacts.some(c=>c.id.startsWith('hand-')&&
  (gripUse(c).force>f.personal.profile.gripN+1e-5||gripUse(c).twist>f.personal.profile.gripN*physics.bar.shaft/2+1e-5)))return
 const kind=hands?'hands':'feet'
 const both=inv.redistributed&&inv.redistributed!==kind
 return {...candidate,redistributed:both?'both':kind,paired:undefined}
}

export function gripUse(c){
 if(!c.patches)return {force:norm(c.forceN),twist:norm(c.coupleNm??zero)}
 const [a,b]=c.patches
 const axis=unit(sub(b.point,a.point))
 return {force:norm(a.forceN)+norm(b.forceN),twist:Math.abs(dot(axis,c.coupleNm))}
}
