import velocity from '../velocity.json' with {type:'json'}
import {seriesKernel} from '../../../../packages/engine/light/series.js'
import tendon from './tendon-curve.json' with {type:'json'}
import table from './fiber.json' with {type:'json'}
import tendons from './tendons.json' with {type:'json'}
import atlas from './physiology.json' with {type:'json'}

const kernel=seriesKernel(tendon,table.active,table.passive,velocity)
const names=atlas.blocks.flatMap(b=>b.names)
export function unit(i,L,T,O,f0,structural,passiveRef){
 const [, , ,a]=tendons.paths[names[i]]
 return kernel(i,L,T,O,a,table.mins[i],f0,structural,passiveRef)
}
export function elasticLeg(leg,scaled,capacity,restriction,weighting,tendonScale=1,passiveScale=tendonScale){
 const tissues=[],cost=[],caps=[],passive=[]
 for(const [i,name] of names.entries()){
  const [F,T,O]=tendons.paths[name],r=scaled.ratios[i]
  const f0=F*capacity*restriction(i)
  const u=unit(i,leg.pathLengths[i],T*r,O*r,f0,F*tendonScale,F*passiveScale)
  const span=Math.max(0,u.full-u.idle)
  const weight=weighting==='activation'?1:F*O*r/100
  tissues.push(u);cost.push(span?span/Math.sqrt(weight):1)
  caps.push(span);passive.push(u.idle)
 }
 return {tissues,cost,caps,passive}
}
