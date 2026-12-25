import table from './fiber.json' with {type:'json'}
import tendons from './tendons.json' with {type:'json'}
import atlas from './physiology.json' with {type:'json'}

const spec=atlas.blocks.flatMap(b=>b.names.map(k=>tendons.paths[k]))
// Rigid-tendon geometry with conserved pennation height. Scale slack
// and optimal length in the bind pose, never by the instantaneous span.
export function fibers(leg,s){
 const delta=[s.hip-s.thigh,s.shin-s.thigh,s.h-s.thigh]
 return spec.map(([peak,slack,opt,alpha],i)=>{
  const ratio=delta.reduce((x,v,j)=>x+v*table.grad[j][i],s.thigh)
  const along=Math.max(0,leg.pathLengths[i]/ratio-slack)/opt
  const height=Math.sin(alpha)
  const normalized=Math.max(table.mins[i],Math.hypot(along,height))
  const F=peak*Math.sqrt(Math.max(0,1-(height/normalized)**2))
  const t=Math.min(300,normalized*100),j=Math.min(299,Math.floor(t))
  const force=a=>F*Math.max(0,a[j]+(t-j)*(a[j+1]-a[j]))
  leg.capacity[i]=force(table.active)
  leg.passive[i]=force(table.passive[i])
  if(normalized>3&&!leg.limited.includes('fiber'))leg.limited.push('fiber')
  return ratio
 })
}
