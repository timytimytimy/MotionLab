import {bundles,groups} from './leg/index.js'
import {dot} from '../../../packages/engine/motor.js'

// Independent per-frame upper envelope. At the selected contact distribution,
// hold the other leg torques and the lumbar psoas tension fixed. Do not feed
// an extremal recruitment back into the observed activation history.
export function extensionLimit(motor,s,recruit){
 const selected=['hip','adduction','knee','ankle'].map(axis=>motor.ledger.find(r=>r.axis===s+'.'+axis))
 const indices=bundles.map(k=>motor.state.ids.indexOf(s+'.'+k))
 if(indices.some(i=>i<0)||selected.some(r=>!r))throw Error('missing leg path')
 const {range}=motor.actuators
 const min=indices.map((j,i)=>bundles[i]==='psoas'?motor.forces[j]:range.min[j])
 const capacity=indices.map((j,i)=>bundles[i]==='psoas'?0:range.span[j])
 const arms=selected.map(row=>{
  const a=new Map(row.terms.map(t=>[t.id,t.arm]))
  return indices.map(i=>a.get(motor.state.ids[i])??0)
 })
 const matrix=arms.map(a=>a.map((v,i)=>v*capacity[i]))
 const E=matrix.slice(1),b=arms.slice(1).map((a,j)=>selected[j+1].target-dot(a,min))
 const r=recruit({E,b,capacity,gradient:matrix[0],weights:capacity.map(()=>0),R:[],bias:[]})
 if(!r.y)return {status:r.status,maxNm:null}
 if(E.some((row,j)=>Math.abs(dot(row,r.x)-b[j])>1e-4))return {status:'residual',maxNm:null}
 const force=r.y.map((y,i)=>y+min[i])
 const maxNm=-dot(arms[0],force)
 const contribution=Object.fromEntries(groups.map(({id,indices})=>[id,
  indices.reduce((v,i)=>v-force[i]*arms[0][i],0)]))
 return {maxNm,contribution,status:'optimal',marginNm:maxNm+selected[0].target}
}
