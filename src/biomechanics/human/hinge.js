import {capacityReport} from '../../../packages/engine/capacity.js'
import {seriesReport} from './series-report.js'
import {elbowCapacity} from './physical.js'
import points from './leg/elbow-points.json' with {type:'json'}
import {inertialPart} from '../../../packages/engine/paths.js'
import {solveSystem} from '../../../packages/engine/system.js'
import {elbowGeometry} from './upper-paths.js'
import {upperStrength,areaScale} from './strength.js'
import {motor,add,sub,mul,cross,dot,norm,unit} from './motor.js'

export function hingeParts(f,load){
 const {mass,radii}=f.personal
 const {forearm_l:e,hand_l:w}=f.joints
 const palm=add(w.world,f.palm)
 return [inertialPart('forearm_l',mass.forearm,mul(add(e.world,w.world),.5),e.orientation,radii.forearm),
  inertialPart('hand_l',mass.hand,mul(add(w.world,palm),.5),w.orientation,radii.hand),
  {name:'weight',m:load,pos:w.world,q:w.orientation,I:[0,0,0]}]
}
export function hingeInverse(f,needs){
 const E=f.joints.forearm_l.world,W=f.joints.hand_l.world
 const net=needs.reduce((a,b)=>add(a,b.forceN),[0,0,0])
 const moment=needs.reduce((a,b)=>add(a,add(b.coupleNm,cross(sub(b.point,E),b.forceN))),[0,0,0])
 return {needs,rows:{forearm_l:{forceN:net,momentNm:moment}}}
}
export function hinge(f,needs,prev,dt,o={}){
 const E=f.joints.forearm_l.world,W=f.joints.hand_l.world
 const d=f.simulation.inverse??=hingeInverse(f,needs)
 const {forceN:net,momentNm:moment}=d.rows.forearm_l
 const target=dot(moment,f.hinge)
 const {scale,profile}=f.personal
 const paths=elbowGeometry(f.angle,scale)
 const names=['biceps_brachii_long','biceps_brachii_short','triceps_long','brachialis','triceps_lateral','brachioradialis']
 const labels=['肱二头肌长头','肱二头肌短头','肱三头肌长头','肱肌','肱三头肌外侧头','肱桡肌']
 const block={structural:names.map(k=>elbowCapacity[k]*areaScale(f.personal,o.capacityMode)),ids:names.map(k=>'l.'+k),axes:['l.elbow'],region:'elbow',target:[target],
  pathLengths:names.map(k=>paths[k].length),arms:names.map(k=>[paths[k].arm]),
  caps:names.map(k=>elbowCapacity[k]*upperStrength(f.personal,o).arm(k))}
 if(o.weighting!=='activation')block.cost=block.caps.map(c=>Math.sqrt(1000*c))
 const result=solveSystem([block],motor,prev,dt,{...o,activationDynamics:true})
 const a=result.parts[0]
 const attachments=Object.fromEntries(Object.entries(points).map(([id,pair])=>[id,pair.map(([bone,...v])=>
  [bone,...v.map(x=>x*(bone==='scapula'?scale.shoulder:scale.lower))])]))
 const groups=names.map((id,i)=>({id,label:labels[i],meshes:[id],sum:a.forces[i],activation:a.a[i],fatigue:a.fatigue[i]}))
 const muscleN=mul(unit(sub(E,W)),a.forces.reduce((x,y)=>x+y,0))
 const reactionN=sub(net,muscleN)
 const report=seriesReport([block],result.state,result.forces,scale)
 const b={...result,bounds:capacityReport(block,a),unmet:a.unmet,l:{attachments,names:groups,limited:names.filter(k=>paths[k].limited),joints:{forearm:{net,reactionN,total:norm(reactionN)}}}}
 if(o.deferred)o.deferred.set(b,report)
 else b.series=report()
 return b
}
