import column from './column.json' with {type:'json'}
import atlas from './extrinsic.json' with {type:'json'}
import split from './fascicles.json' with {type:'json'}
const fibres=Array.from({length:44},()=>new Float64Array(51*split.keys.length))
for(const [k,...values] of split.sparse)values.forEach((v,i)=>fibres[i][k]=v/1e7)
const samples=Array.from({length:44},()=>new Float64Array(51*atlas.keys.length))
for(const [k,...values] of atlas.sparse)values.forEach((v,i)=>samples[i][k]=v/1e6)
// Reference isolated isometric extension about L5/S1, both sides at neutral.
// A neutral moment does not identify strength separately at 17 cuts.
const ext=column.caps.map((_,j)=>column.data[4][102+51*j]>0&&[0,1,5].includes(column.groups[j]))
export const backReference=column.caps.reduce((s,c,j)=>s+(ext[j]?c*column.data[4][102+51*j]:0),0)
export function spinalScale(i,o,area,size,parent=i){
 return ext[parent]&&o.backMVC?o.backMVC/(backReference*size):area*o.power
}
// TL model path wrenches. Reference scapula is held on the rib cage.
// At the shoulder and hip the *same* tension is used, not a second motor.
export function extendTrunk(rows,paths,get,size,pelvis,limbs){
 const shared=[]
 // Retain original OpenSim forces. Each child inherits the parent's
 // calibration, but is no longer obliged to coactivate with its neighbours.
 paths.parents=[]
 for(const [k,[parent,child]] of split.keys.entries()){
  const index=child?paths.caps.length:parent
  paths.groups[index]=paths.groups[parent]
  paths.caps[index]=split.caps[k]
  paths.parents[index]=parent
  rows.forEach((r,i)=>{
   const at=j=>get.interpolate(fibres,d=>d[51*k+3*i+j])
   const a=at(1),b=at(2),c=Math.cos(r.angle-pelvis),s=Math.sin(r.angle-pelvis)
   r.arms[index]=size*at(0);r.ant[index]=c*a-s*b;r.sup[index]=s*a+c*b
  })
 }
 const append=k=>{
  rows.forEach((r,i)=>{
   const at=j=>get.interpolate(samples,d=>d[51*k+3*i+j])
   const a=at(1),b=at(2),c=Math.cos(r.angle-pelvis),s=Math.sin(r.angle-pelvis)
   r.arms.push(size*at(0));r.ant.push(c*a-s*b);r.sup.push(s*a+c*b)
  })
 }
 for(const [k,[family]] of atlas.keys.entries()){
  if(k<2)continue
  paths.groups.push(family==='trap_'?9:family==='SerrAnt'?8:7)
  paths.caps.push(atlas.caps[k])
  append(k)
 }
 for(const [s,blocks] of limbs.entries()){
  for(const [k,name] of ['latissimus_dorsi','psoas'].entries()){
   const id=(s?'r.':'l.')+name
   const source=blocks.find(b=>b.ids.includes(id))
   if(!source)throw Error('missing shared path '+id)
   shared.push({source,i:source.ids.indexOf(id),id})
   append(k)
  }
 }
 return shared
}
