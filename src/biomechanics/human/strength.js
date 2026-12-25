import {pectoralPaths} from './pectoral.js'
import {elbowCapacity} from './physical.js'
import {elbowGeometry,wristPaths} from './upper-paths.js'
import {Quaternion} from 'three'
import {bodyProfile} from './mass.js'
import {scaledLeg} from './leg/scaled.js'
import {unit} from './leg/contractile.js'
import {extensorIds} from './leg/patella.js'
import {bundles} from './leg/index.js'
import tendons from './leg/tendons.json' with {type:'json'}

// Constant lean fraction and similar fascicle proportions are priors.
export const sizeFactor=person=>person.mass.kg/(bodyProfile.kg*person.scale.h)
export const areaScale=(person,mode)=>mode==='reference'?1:sizeFactor(person)
const cache=new WeakMap()
const probes={kneeMVC:[2,-1,extensorIds],hipMVC:[0,-1,null],ankleMVC:[3,-1,null]}
// Isolated maximal extension/plantar-flexion with passive torque removed.
// One scalar per disjoint family. No per-actuator fit to the requested lift.
export function calibration(person,mode='size'){
 const tendon=areaScale(person,mode),passive=tendon
 const s=person.scale
 const leg={arms:[],capacity:[],passive:[],pathLengths:[]}
 const g=scaledLeg(leg,[90,0,60,0],s)
 const out={},assigned=new Set()
 for(const [key,[axis,sign,names]] of Object.entries(probes)){
  const indices=bundles.flatMap((name,i)=>sign*leg.arms[i][axis]>0&&(!names||names.includes(name))?[i]:[])
  for(const i of indices){
   if(assigned.has(i))throw Error('重复标定 '+bundles[i])
   assigned.add(i)
  }
  // Keep the original disjoint recruitment families at every test angle.
  // The path length, line of pull and tendon equilibrium vary with posture.
  function at(points,ratios){
   return factor=>indices.reduce((sum,i)=>{
    const arm=sign*points.arms[i][axis]
    if(arm<=0)return sum
    const [F,T,O]=tendons.paths[bundles[i]],r=ratios[i]
    const path=unit(i,points.pathLengths[i],T*r,O*r,F*factor,F*tendon,F*passive)
    return sum+arm*(path.full-path.idle)
   },0)
  }
  const torque=at(leg,g.ratios)
  function posture(hip,knee){
   const points={arms:[],capacity:[],passive:[],pathLengths:[]}
   const geometry=scaledLeg(points,[hip,0,knee,0],s)
   if(points.limited.length)throw Error('测力姿态超出路径范围')
   return at(points,geometry.ratios)
  }
  function fit(target){
   let lo=0,hi=tendon
   while(hi<8&&torque(hi)<target)hi*=2
   if(torque(hi)<target)throw RangeError('标定力矩超出可辨识范围')
   for(let j=0;j<35;j++){
    const mid=(lo+hi)/2
    if(torque(mid)<target)lo=mid
    else hi=mid
   }
   if(Math.abs(torque(hi)-target)>.01)throw RangeError('标定未收敛')
   return hi
  }
  out[key]={Nm:torque(tendon),indices,torque,fit,posture}
 }
 return out
}
export function legStrength(person,o){
 const base=areaScale(person,o.capacityMode)*o.power
 const key=[base,o.capacityMode,o.kneeMVC,o.hipMVC,o.ankleMVC].join(',')
 if(cache.get(person)?.key===key)return cache.get(person).factors
 const factors=bundles.map(()=>base)
 if(o.kneeMVC||o.hipMVC||o.ankleMVC){
  for(const [k,{indices,fit}] of Object.entries(calibration(person,o.capacityMode)))if(o[k]){
   const factor=fit(o[k])
   for(const i of indices)factors[i]=factor
  }
 }
 cache.set(person,{key,factors})
 return factors
}

// Elbow at 90 degrees, wrist neutral. Isolated flexors and extensors are
// disjoint. Biarticular paths retain the same gain at the shoulder.
const upperCache=new WeakMap()
export function upperStrength(person,o){
 const area=areaScale(person,o.capacityMode),base=area*(o.power??person.profile.power)
 const key=[base,o.elbowMVC,o.tricepsMVC,o.wristMVC,o.shoulderMVC].join(',')
 if(upperCache.get(person)?.key===key)return upperCache.get(person)
 const arm=elbowGeometry(90,person.scale)
 const wrist=wristPaths(new Quaternion(),[0,-1,0],[0,0,1],1,person.scale)
 const sum=(sign)=>Object.entries(arm).reduce((s,[id,p])=>s+Math.max(0,sign*p.arm)*elbowCapacity[id],0)
 const flex=sum(1),ext=sum(-1),hand=wrist.reduce((s,p)=>s+Math.max(0,p.arms[0])*p.cap,0)
 const intended=(value,ref)=>value?value/ref:base
 const shoulder=flexionTest(person.scale)
 const result={key,flex,ext,hand,shoulder,
  arm(id){
   if(!arm[id])return shoulder.contributors[id]?intended(o.shoulderMVC,shoulder.Nm):base
   return arm[id].arm>0?intended(o.elbowMVC,flex):intended(o.tricepsMVC,ext)
  },
  wrist(id){return wrist.find(p=>p.name===id).arms[0]>0?intended(o.wristMVC,hand):base}
 }
 upperCache.set(person,result)
 return result
}

// Passive-corrected single shoulder flexion test with the arm hanging,
// elbow flexors excluded. Same attachment offsets and spherical routing.
import {anatomy} from './body-spec.js'
import offsets from './offsets.json' with {type:'json'}
import {span} from '../../../packages/engine/paths.js'
import {routeRadius} from './socket.js'
import {norm,cross} from '../../../packages/engine/motor.js'
export function flexionTest(s){
 const contributors={}
 for(const p of pectoralPaths('l',s,[0,-1,0],[0,0,1],[1,0,0]))
  if(p.arm[0]<0)contributors[p.id]=-p.arm[0]*p.F
 for(const [id,,force,x,y,z,t,lever] of anatomy.shoulder){
  if(lever||id.startsWith('pectoralis_major')||id==='supraspinatus')continue
  const origin=[x*s.shoulder,y*s.torso,z*s.shoulder], [a,b]=offsets[id]??[0,0]
  const insert=[b*s.upper,-t*s.upper,a*s.upper]
  const radius=Math.min(routeRadius(id)*s.shoulder,-insert[1]*.8,norm(origin))
  const arm=-cross(insert,span(origin,insert,{center:[0,0,0],radius}).pull)[0]
  if(arm>0)contributors[id]=arm*force
 }
 return {contributors,Nm:Object.values(contributors).reduce((a,b)=>a+b,0)}
}
