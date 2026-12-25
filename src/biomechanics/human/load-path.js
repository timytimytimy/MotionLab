import {equilibrium} from './reactions.js'

// Quasi-static audit independent of muscle optimization. Preserve each
// parent segment's mass and first moment when resolving smaller segments.
const plus=(a,b,k=1)=>a.map((v,i)=>v+k*b[i])
const mid=(a,b)=>a.map((v,i)=>(v+b[i])/2)
const gravity=([kg,p])=>({point:p.toArray?.()??p,forceN:[0,-9.81*kg,0]})
function distribute([kg,center],parts){
 const avg=parts.reduce((a,[p,w])=>plus(a,p,w),[0,0,0])
 const correction=plus(center.toArray?.()??center,avg,-1)
 return parts.map(([p,w])=>({point:plus(p,correction),forceN:[0,-9.81*kg*w,0]}))
}
function cut(origin,loads){
 const r=equilibrium(loads.map(c=>({...c,point:plus(c.point,origin,-1)})))
 return {forceN:r.forceN,momentNm:r.momentNm,force:r.errorN,moment:r.errorNm}
}
export function loadPath(frame,support){
 const body=frame.contact?.body??support?.body
 if(body?.length!==11||!support?.contacts||!frame.joints.neck_01)return null
 const at=k=>frame.joints[k].world
 const side=['l','r'],arms=[],legs=[],rows={}
 const barLoads=(support.onBar??[]).map(r=>({...r,forceN:r.forceN.map(v=>-v)}))
 const get=id=>support.contacts.find(c=>c.id===id)
 if(side.some(s=>!get('foot-'+s)||!barLoads.some(c=>c.id==='hand-'+s)))
  return {unavailable:'缺少手或足接触数据'}
 const pieces=distribute(body[2],side.flatMap(s=>[
  [mid(at('hand_'+s),barLoads.find(c=>c.id==='hand-'+s).point),.075],
  [mid(at('forearm_'+s),at('hand_'+s)),.15],
  [mid(at('upper_arm_'+s),at('forearm_'+s)),.275]]))
 side.forEach((s,i)=>{
  const limb=[barLoads.find(c=>c.id==='hand-'+s)]
  const leg=[get('foot-'+s)]
  const seg=body.slice(3+4*i,7+4*i).map(gravity)
  for(const [j,name] of ['hand','forearm','upper_arm','scapula','clavicle'].entries()){
   if(j<3)limb.push(pieces[3*i+j])
   rows[name+'_'+s]=cut(at(name+'_'+s),limb)
  }
  for(const [j,name] of ['foot','shin','thigh'].entries()){
   leg.push(...(j===1?seg.slice(1,3):[seg[j===0?0:3]]))
   rows[name+'_'+s]=cut(at(name+'_'+s),leg)
  }
  arms.push(...limb);legs.push(...leg)
 })
 const spine=['neck_01','spine_05','spine_04','spine_03','spine_02','spine_01']
 const trunk=distribute(body[1],spine.map((k,i)=>[at(k),[.18,.15,.19,.18,.16,.14][i]]))
 const above=[]
 for(const [i,k] of spine.entries()){
  if(i===1)above.push(...arms,...barLoads.filter(c=>c.id==='back'))
  if(i===2)above.push(...support.contacts.filter(c=>c.id.startsWith('back-')))
  above.push(trunk[i])
  rows[k]=cut(at(k),above)
 }
 const residual=equilibrium([...above,...legs,gravity(body[0]),...support.contacts.filter(c=>c.id.startsWith('pelvis-'))])
 return {rows,residual,scope:'quasi-static external wrenches'}
}
