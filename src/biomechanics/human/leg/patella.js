import {add,sub,mul,norm,unit} from '../../../../packages/engine/motor.js'
import {bundles} from './index.js'
export const extensorIds=['recfem','vasint','vaslat','vasmed']
const indices=extensorIds.map(k=>bundles.indexOf(k))
// The patella is constrained in this model. Infer the equivalent tendon
// load from virtual power, retaining a free contact couple at the cut.
// Do not multiply the effective moment arm by the ratio a second time.
export function patellarTransfer(paths,forces,world,kneeNeed){
 let q=[0,0,0],pt=[0,0,0],force=0,tendon=0,deltaNm=0
 const terms=[]
 for(const i of indices){
  const name=bundles[i],p=paths[name],a=p.tibialArm
  const ratio=p.arms[2]/a
  if(!Number.isFinite(ratio)||a>=-1e-5||ratio<=0)return {valid:false}
  const F=forces[i],T=F*ratio
  const u=unit(sub(p.points.at(-2),p.points.at(-1)))
  q=add(q,world(p.cuts[1]),F)
  pt=add(pt,world(u),T)
  force+=F;tendon+=T;deltaNm+=T*a-p.arms[2]*F
  terms.push({name,ratio,arm:a,forceN:F,tendonN:T})
 }
 const reaction=add(sub(kneeNeed,q),pt)
 return {valid:true,terms,quadricepsN:force,patellarN:tendon,ratio:force>1e-6?tendon/force:null,
  deltaNm,proximal:q,distal:pt,reaction,patellofemoralN:norm(reaction)}
}
