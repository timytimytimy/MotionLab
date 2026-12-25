import materials from './series-material.json' with {type:'json'}
import curve from './leg/tendon-curve.json' with {type:'json'}
// Energy integral of the same piecewise-linear normalized Millard curve.
// The upper-body equivalent slack lengths are group priors. They are
// diagnostic only until independent fibre lengths can be fitted.
const energy=[0]
for(let j=1;j<curve.length;j++)energy.push(energy[j-1]+(curve[j]+curve[j-1])/20000)
export function tendonState(force,scale,slack){
 const n=force/scale
 if(!(slack>0&&n>=0&&n<=curve.at(-1)&&Number.isFinite(scale)&&scale>0))return null
 let lo=0,hi=curve.length-1
 while(hi-lo>1){
  const mid=(lo+hi)>>1
  if(curve[mid]<n)lo=mid
  else hi=mid
 }
 const x=n===0?0:(n-curve[lo])/(curve[hi]-curve[lo])
 const strain=(lo+x)/10000
 return {strain,extension:strain*slack,joules:scale*slack*(energy[lo]+(curve[lo]+n)*x/20000)}
}
export function attachSeries(blocks,state,forces,scale){
 const rows={},index=new Map(state.ids.map((k,i)=>[k,i]))
 for(const block of blocks)for(const [i,id] of block.ids.entries()){
  const axial=id.startsWith('spine.')
  const spec=materials[id.endsWith('.pectoralis_major_abdominal')?'pectoralis_major_sternocostal':axial?id.split('.').slice(0,2).join('.'):id.slice(2)]
  if(!spec||id in rows)continue
  const length=spec[0]*(axial?scale.torso:scale.upper)
  rows[id]=tendonState(forces[index.get(id)],block.structural?.[i]??block.caps[i],length)
 }
 return rows
}

// Retain only the parameters needed for the higher-level tendon report.
export function seriesReport(blocks,state,forces,scale){
 const compact=blocks.map(({ids,structural,caps})=>({ids,structural,caps}))
 return ()=>attachSeries(compact,state,forces,scale)
}
