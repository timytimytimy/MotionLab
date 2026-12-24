import {add,mul,norm} from './motor.js'
// Aggregate only coplanar patches on the same body. A centre of pressure
// is undefined without normal reaction. No inference of stick from force alone.
export function patchHistory(sites,previous,mu,tolerance=1e-5){
 const result={}
 for(const {id,point,forceN:f} of sites){
  const a=result[id]??={forceN:[0,0,0],sum:[0,0,0],marginN:Infinity,count:0}
  a.forceN=add(a.forceN,f);a.sum=add(a.sum,point,f[1])
  if(f[1]>tolerance){
   a.marginN=Math.min(a.marginN,mu*f[1]-Math.hypot(f[0],f[2]))
   a.count++
  }
 }
 for(const [id,a] of Object.entries(result)){
  const normal=a.forceN[1]
  a.loaded=normal>tolerance
  a.cop=a.loaded?mul(a.sum,1/normal):null
  a.marginN=Number.isFinite(a.marginN)?a.marginN:null
  const before=previous?.[id]?.loaded
  a.change=before==null||before===a.loaded?null:a.loaded?'load':'unload'
  a.state=normal< -tolerance||a.marginN< -tolerance?'invalid':!a.loaded?
   (norm(a.forceN)>tolerance?'invalid':'unloaded'):a.marginN<=tolerance?'friction-boundary':'supported'
  delete a.sum
 }
 return result
}
