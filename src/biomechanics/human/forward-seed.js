import materials from './series-material.json' with {type:'json'}
import leg from './leg/tendons.json' with {type:'json'}
import {segments} from './segments.js'
import {hingeParts} from './hinge.js'
import {levels} from './column.js'
import {physics as P} from './physical.js'
import {sub,cross,norm,unit,mul,add} from './motor.js'

// Zero joint coordinates are the input posture. Inertia axes are rotated
// into this frame exactly once. Only fixed anatomical names enter XML.
export function seedModel(f,task,trial){
 const full=task.scope==='body-bar',bar=f.equipment.bar,b=f.simulation.motor
 if(!b)throw Error(f.error??'缺少初始募集')
 if(full&&!trial.loadKg)throw Error('自由杠铃需要正质量')
 const parts=full?segments(f,{grip:trial.gripM*100}):hingeParts(f,trial.loadKg)
 const pos=k=>f.joints[k].world
 const part=k=>parts.find(p=>p.name===k)
 const X=[1,0,0],Y=[0,1,0],Z=[0,0,1],zero=[0,0,0]
 const str=v=>v.join(' '),at=(p,o)=>str(sub(p,o))
 const axes=[],links=[]
 let eq=''
 function hinge(name,axis,link){
  const row=b.ledger.find(r=>r.axis===name),disc=b.spine?.discs.find(r=>r.name===name)
  if(!row||norm(axis)<.99)throw Error('初始轴退化 '+name)
  // Transport the original total moment to the coarser hinge. Never fill
  // a recruitment deficit. Its signed error remains in the initial torque.
  const shift=disc?-f.simulation.inverse.rows[link].momentNm[0]-disc.moment:0
  axes.push({name,terms:row.terms,external:disc?disc.pressure+disc.passive+(disc.bearingNm??0)+shift:0})
  // Diagonal short-range stiffness; damping time is a model assumption.
  let stiffness=0
  for(const {id,arm,active} of row.terms){
   const key=id.startsWith('spine.')?id.split('.').slice(0,2).join('.'):id.slice(2)
   const length=materials[key]?.[1]??leg.paths[key]?.[2]
   if(length)stiffness+=23.4*Math.max(0,arm*active)/length
  }
  return '<joint axis="'+str(axis)+'" stiffness="'+stiffness+'" damping="'+(.02*stiffness)+'"/>'
 }
 function body(name,parent,origin,contents){
  const p=part(name),[x,y,z,w]=p.q
  const I=p.I.map(n=>Math.max(1e-8,n))
  links.push(name)
  const inner=contents()
  return '<body name="'+name+'" pos="'+at(origin,parent)+'"><inertial pos="'+at(p.pos,origin)+'" quat="'+str([w,x,y,z])+'" mass="'+p.m+'" diaginertia="'+str(I)+'"/>'+inner+'</body>'
 }
 const model=f.equipment.bar?'bar':'hand_l'
 const pad=(id,o)=>f.simulation.inverse.contacts.filter(x=>x.id===id).map(({point})=>
  '<geom type="sphere" size=".018" pos="'+at(add(point,[0,.018,0]),o)+'" contype="2" conaffinity="1"/>').join('')
 const ends=['l','r']
 const legs=(root,s)=>{
  const k=name=>name+'_'+s,side=s==='l'?1:-1
  const H=pos(k('thigh')),K=pos(k('shin')),A=pos(k('foot'))
  const u=unit(sub(K,H)),v=unit(sub(A,K)),tilt=Math.atan2(u[2],-u[1]),toe=f.toe??0
  const ankle=[Math.cos(toe),0,-side*Math.sin(toe)]
  const knee=cross(u,v)
  return body(k('thigh'),root,H,()=>hinge(s+'.hip',mul(X,-1))+hinge(s+'.adduction',[0,-side*Math.sin(tilt),-side*Math.cos(tilt)])+
   body(k('shin'),H,K,()=>hinge(s+'.knee',norm(knee)>.01?unit(knee):ankle)+body(k('knee'),K,K,()=>'')+
    body(k('foot'),K,A,()=>hinge(s+'.ankle',mul(ankle,-1))+pad('foot-'+s,A))))
 }
 const arms=(root,s)=>{
  const k=name=>name+'_'+s,out=mul(X,s==='l'?1:-1)
  const S=pos(k('upper_arm')),E=pos(k('forearm')),W=pos(k('hand'))
  const bend=cross(unit(sub(E,S)),unit(sub(W,E)))
  const elbow=norm(bend)>.025?unit(bend):mul(out,task.supine?1:-1)
  eq+='<connect body1="'+k('hand')+'" body2="bar" anchor="'+at(f.handPoints[s],W)+'" solref=".006 1"/>'
  return body(k('upper_arm'),root,S,()=>hinge(s+'.shoulderX',X)+hinge(s+'.shoulderY',Y)+hinge(s+'.shoulderZ',Z)+
   body(k('forearm'),S,E,()=>hinge(s+'.elbow',elbow)+body(k('hand'),E,W,()=>'')))
 }
 function column(o,i){
  const name='spine_0'+(i+1),p=pos(name)
  return body(name,o,p,()=>{
   const neck=pos('neck_01')
   let chunk=hinge(levels[[0,3,6,9,12][i]],mul(X,-1),name)
   if(i<4)return chunk+column(p,i+1)
   chunk+=body('neck_01',p,neck,()=>pad('head',neck))
   if(task.backContact){
    const c=add(bar.position,Y,-(.04+P.bar.shaft/2))
    chunk+='<geom type="capsule" size=".04" fromto="'+at(add(c,X,-.13),p)+' '+at(add(c,X,.13),p)+'" contype="4" conaffinity="8"/>'
   }
   return chunk+ends.map(s=>pad('back-'+s,p)+arms(p,s)).join('')
  })
 }
 function assemble(){
  if(!full){
   const E=pos('forearm_l'),W=pos('hand_l')
   return body('forearm_l',zero,E,()=>hinge('l.elbow',f.hinge)+body('hand_l',E,W,()=>trial.loadKg?body('weight',W,W,()=>''):''))
  }
  const root=part('pelvis').pos
  const floor=y=>'<geom type="plane" size="3 3 .1" pos="0 '+y+' 0" zaxis="0 1 0" contype="1" conaffinity="2"/>'
  const bench=task.supine?'<geom type="box" size=".16 .03 .7" pos="0 '+(P.padY-.03)+' '+((pos('head')[2]+root[2])/2)+'" contype="1" conaffinity="2"/>':''
  const human=body('pelvis',zero,root,()=>'<freejoint/>'+ends.map(s=>pad('pelvis-'+s,root)+legs(root,s)).join('')+column(root,0))
  const shaft=unit(sub(f.handPoints.l,f.handPoints.r))
  const dx=x=>at(add(bar.position,shaft,x),bar.position)
  const load=body('bar',zero,bar.position,()=>'<freejoint/><geom type="capsule" fromto="'+dx(-.66)+' '+dx(.66)+'" size="'+P.bar.shaft/2+'" contype="8" conaffinity="4"/>'+
   (task.plateSupport?[-1,1].map(s=>'<geom type="cylinder" zaxis="'+str(shaft)+'" pos="'+dx(s*P.plateStation)+'" size="'+P.bar.plate/2+' .04" contype="2" conaffinity="1"/>').join(''):''))
  return floor(task.floorY)+bench+human+load
 }
 const scene=assemble()
 const xml='<mujoco><compiler angle="radian" balanceinertia="true"/><option gravity="0 -'+P.gravity+' 0" timestep=".001" integrator="implicitfast" cone="elliptic"/><default><geom friction="'+P.friction+' .001 .0001" solref=".006 1"/></default><worldbody>'+scene+'</worldbody><equality>'+eq+'</equality></mujoco>'
 return {xml,axes,full,object:links.indexOf(model)+1,grip:f.personal.profile.gripN,unmet:b.unmet,
  paths:b.state.ids.map((id,i)=>({id,force:b.forces[i],activation:b.state.a[i],fatigue:b.state.fatigue[i],capacity:b.actuators.caps[i],passive:b.actuators.passive[i]}))}
}
