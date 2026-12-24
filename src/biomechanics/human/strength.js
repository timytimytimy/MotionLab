import {physics} from './physical.js'
import {bodyProfile} from './mass.js'
import {scaledLeg} from './leg/scaled.js'
import {unit} from './leg/contractile.js'
import {extensorIds} from './leg/patella.js'
import {bundles} from './leg/index.js'
import tendons from './leg/tendons.json' with {type:'json'}

// Constant lean fraction and similar fascicle proportions are priors.
export const sizeFactor=person=>person.mass.kg/(bodyProfile.kg*person.scale.h)
const cache=new WeakMap()
const probes={kneeMVC:[2,-1,extensorIds],hipMVC:[0,-1,null],ankleMVC:[3,-1,null]}
// Isolated maximal extension/plantar-flexion with passive torque removed.
// One scalar per disjoint family. No per-actuator fit to the requested lift.
export function calibration(person,mode='size'){
 const area=sizeFactor(person),v70=mode==='v70'
 const tendon=v70?physics.pathScale:area,passive=v70?1:area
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
  function torque(factor){
   return indices.reduce((sum,i)=>{
    const [F,T,O]=tendons.paths[bundles[i]],r=g.ratios[i]
    const path=unit(i,leg.pathLengths[i],T*r,O*r,F*factor,F*tendon,F*passive)
    return sum+sign*leg.arms[i][axis]*(path.full-path.idle)
   },0)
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
  out[key]={Nm:torque(tendon),indices,torque,fit}
 }
 return out
}
export function legStrength(person,o){
 const base=(o.capacityMode==='v70'?physics.pathScale:sizeFactor(person))*o.power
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
