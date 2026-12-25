import {physics} from './physical.js'
import {inertialPart} from '../../../packages/engine/paths.js'
import {anatomy} from './body-spec.js'


const between=(a,b,t=.5)=>a.map((v,j)=>v+t*(b[j]-v))
export function segments(f,p){
 const {mass,radii}=f.personal??anatomy
 const at=k=>f.joints[k].world
 const cache={}
 function rotation(k){
  if(!f.joints[k])return [0,0,0,1]
  const j=f.joints[k]
  if(cache[k])return cache[k]
  const [x,y,z,w]=rotation(j.parent),[a,b,c,d]=j.rotation
  return cache[k]=[x*d+w*a+y*c-z*b,y*d+w*b+z*a-x*c,z*d+w*c+x*b-y*a,w*d-x*a-y*b-z*c]
 }
 const parts=[]
 // Segment-frame inertia ellipsoid approximations. Quaternions xyzw.
 function add(name,m,pos,radii){
  parts.push(inertialPart(name,m,pos,rotation(name),radii))
 }
 const bar=f.equipment.bar
 add('pelvis',mass.pelvis,between(at('thigh_l'),at('thigh_r')),radii.pelvis)
 const spine=['spine_01','spine_02','spine_03','spine_04','spine_05','neck_01']
 for(let i=0;i<5;i++)add(spine[i],mass.trunk*[.14,.16,.18,.19,.15][i],
   between(at(spine[i]),at(spine[i+1])),radii.spine)
 add('neck_01',mass.trunk*.18,at('head'),radii.neck)
 for(const s of ['l','r']){
  const joint=id=>at(id+'_'+s)
  const H=joint('thigh'),K=joint('shin'),A=joint('foot')
  const S=joint('upper_arm'),E=joint('forearm'),W=joint('hand')
  const G=bar.position.slice()
  const dx=(s==='l'?1:-1)*p.grip/200
  G[0]+=dx*Math.cos(p.response?.roll??0)
  if(p.response?.roll)G[1]+=dx*Math.sin(p.response.roll)
  add('thigh_'+s,mass.thigh,between(H,K,.4),radii.thigh)
  add('knee_'+s,mass.patella,K,radii.knee)
  add('shin_'+s,mass.shin,between(K,A,.45),radii.shin)
  add('foot_'+s,mass.foot,between(A,joint('toes')),radii.foot)
  add('upper_arm_'+s,mass.upperArm??mass.arms*.275,between(S,E),radii.upperArm)
  add('forearm_'+s,mass.forearm??mass.arms*.15,between(E,W),radii.forearm)
  add('hand_'+s,mass.hand??mass.arms*.075,between(W,f.handPoints?.[s]??G),radii.hand)
 }
 const m=bar.massKg,shaft=Math.min(m,physics.shaftKg),plates=m-shaft
 const lateral=shaft*physics.bar.length**2/12+plates*(physics.plateStation**2+(physics.bar.plate/2)**2/4)
 parts.push({name:'bar',m,pos:bar.centerOfMass??bar.position,q:bar.rotation,
  I:[shaft*(physics.bar.shaft/2)**2/2+plates*(physics.bar.plate/2)**2/2,lateral,lateral]})
 return parts
}
