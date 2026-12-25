import {resolveCapsule} from './capsule.js'
// Neutral humeral sphere and glenoid patch from the same rig as the
// kinematics. Reproduce in experiments/v88/anatomy.py. Distances are m.
import {Quaternion,Vector3} from 'three'
import {dot,unit,cross,mul,sub} from '../../../packages/engine/motor.js'
import {span} from '../../../packages/engine/paths.js'
export const ballRadius=.02170200579
const normal=[.82418979,.30098448,.47970775]
const half=[.02625311947/2,.02877239073/2]
export function socket(joints,s,size){
 const sign=s==='l'?1:-1
 const q=new Quaternion(...joints['scapula_'+s].orientation)
 const turn=v=>new Vector3(...v).applyQuaternion(q).toArray()
 const n=unit([normal[0]*sign,normal[1],normal[2]])
 const a=unit(cross(n,[0,sign,0])),u=mul(cross(a,n),sign)
 // Ellipse of surface normals at the rim of a spherical cap.
 const slopes=half.map(x=>x/Math.sqrt(ballRadius**2-x*x))
 return {size,axis:turn(n),apAxis:turn(a),up:turn(u),slopes,radius:ballRadius*size}
}
// The wrap is carried by the distal bone. Its force plus the distal
// insertion equals the tangent at the proximal exit, not the insertion.
export function headPath(origin,insert,radius){
 const shape={center:[0,0,0],radius}
 const r=span(origin,insert,shape)
 const line=r.arc?mul(span(insert,origin,shape).pull,-1):r.pull
 return {...r,line}
}
export function socketForce(g,f){
 const axial=dot(g.axis,f),ap=dot(g.apAxis,f),superior=dot(g.up,f)
 const rim=Math.hypot(ap/g.slopes[0],superior/g.slopes[1])
 const length=Math.hypot(...f)
 const point=length>1e-8?mul(f,-g.radius/length):null
 return {axial,ap,superior,point,rimRatio:axial>0?rim/axial:null,...resolveCapsule(g,axial,ap,superior)}
}
// The reaction on the humerus is net - muscle. Project to a cone in
// the moving scapular basis, including the ellipse's unequal rim radii.
export function socketCone(g,net,lines){
 function affine(v){
  return {offset:dot(v,net),terms:lines.map(t=>t?-dot(v,t):0)}
 }
 return [affine(g.axis),affine(mul(g.apAxis,1/g.slopes[0])),affine(mul(g.up,1/g.slopes[1]))]
}

// Minimum neutral mesh clearance for each superficial muscle (mm).
// Deep cuff and tissue overlapping the bone use the fitted head itself.
const clearance={deltoid_anterior:22.10,deltoid_lateral:25.27,deltoid_posterior:30.39,
 pectoralis_major_sternocostal:40.67,pectoralis_major_clavicular:33.91,coracobrachialis:29.13,
 latissimus_dorsi:40.44,triceps_long:24.32,teres_major:30.80}
export const routeRadius=id=>Math.max(ballRadius,(clearance[id]??0)/1000)
