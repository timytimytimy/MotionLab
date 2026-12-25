import {archivedCapacity} from '../../legacy/v71.js'
import {areaScale} from './strength.js'
import {extendTrunk,spinalScale} from './axial.js'
import {splitRibs} from './rib-paths.js'
import atlas from './column.json' with {type:'json'}
import labels from './trunk-groups.json' with {type:'json'}
import {sample,levels,stress,tissue} from './column.js'
import {transferReport} from './transfer-report.js'
import {addWall} from './wall.js'
import {ribFreedom,ribUpdate} from './rib-equilibrium.js'
import {discCore,girdle,ribBridge} from './section-load.js'
import {equilibrium} from './reactions.js'
import {cavity,pressureTarget} from './spine.js'
import {add,sub,cross,mul,dot,motor} from './motor.js'

const rad=Math.PI/180
const names=labels.slice(0,5).concat([['多裂肌','deep_spinal_muscles'],['肋间肌群',''],['颈胸深层肌群',''],['前锯肌','serratus_anterior'],['斜方肌','trapezius'],['腹横肌','transversus_abdominis']])
// Transfer adjacent cut wrenches to the SAME point before interpolation.
// A distributed transition, not seventeen independent motion measurements.
function transfer(f,centres){
 const d=f.simulation.inverse
 const shoulder=mul(add(f.joints.upper_arm_l.world,f.joints.upper_arm_r.world),.5)
 const loads=[...d.needs.filter(x=>/^(upper_arm|forearm|hand)_/.test(x.id)),...d.grip.contacts,
  ...d.contacts.filter(x=>x.id.startsWith('back-')).map(x=>({...x,forceN:mul(x.forceN,-1)}))]
 const net=equilibrium(loads.map(x=>({...x,point:sub(x.point,shoulder)})))
 const [,down,back]=net.forceN
 const moment=-net.momentNm[0]
 const cuts=centres.map(x=>[x[2],x[1]]),origin=[shoulder[2],shoulder[1]]
 const patches=f.personal?ribBridge(cuts,origin,down,back,moment,f.columnPose?.flex?.thoracic):girdle(cuts,origin,down,moment)
 return (i,t,at)=>{
  // Remove exactly the part included by the coarse shoulder cut,
  // then add the equivalent distributed rib load. At L5 both cancel.
  const {force,couple,share,shear}=patches[i], fraction=Math.min(1,5-t)
  const fy=force-fraction*down,fz=(shear??share*back)-fraction*back
  return {rib:patches[i].local,fy,fz,moment:couple-fraction*moment+(shoulder[2]-at[2])*fy-(shoulder[1]-at[1])*fz}
 }
}
function slice(f,t,at){
 const keys=['spine_01','spine_02','spine_03','spine_04','spine_05','neck_01']
 const i=Math.min(4,Math.floor(t)),u=t-i
 const pos=j=>f.joints[keys[j]].world

 const get=j=>{
  const r=f.simulation.inverse.rows[keys[j]]
  return [...r.forceN,...add(r.momentNm,cross(sub(pos(j),at),r.forceN))]
 }
 const [fx,fy,fz,mx,my,mz]=add(mul(get(i),1-u),get(i+1),u)
 return {fy,fz,moment:-mx,lateralN:fx,offAxisNm:[my,mz]}
}

function sections(f,get,size,pelvis){
 const centres=levels.map((_,i)=>{
  // The rendered links are not the OpenSim disc origins. Transport to
  // each anatomical centre in the pelvis frame, including a supine pelvis.
  const hip=mul(add(f.joints.thigh_l.world,f.joints.thigh_r.world),.5)
  const z=get(6*i)*size,y=get(6*i+1)*size,c=Math.cos(pelvis),s=Math.sin(pelvis)
  return add(hip,[0,c*y-s*z,c*z+s*y])
 })
 const shift=transfer(f,centres)
 return {centres,cutAt(i){
  const t=4.8*(get(6*i+1)-get(1))/(get(97)-get(1))
  const at=centres[i],cut=slice(f,t,at)
  const delta=shift(i,t,at)
  for(const key of ['fy','fz','moment'])cut[key]+=delta[key]
  if(delta.rib)cut.rib=delta.rib
  return cut
 }}
}
export function waistDemand(f){
 const g=f.columnPose,pelvis=g.pelvis
 return sections(f,sample({...g,spine:{pelvis}}),f.personal.scale.torso,pelvis).cutAt(0)
}

export function trunk(f,o,prev,dt){
 const {block,finish}=prepareTrunk(f,o)
 return finish(motor(block,prev,dt,o))
}
export function prepareTrunk(f,o,limbs=[]){
 const g=f.columnPose??{pitch:f.stack?.chest??-Math.PI/2,pelvis:f.stack?.pelvis??-Math.PI/2}
 const {pelvis,flex,event}=g
 const size=f.personal?.scale.torso??1
 const air=o.task?.pressureCoupling&&o.coupling?cavity(o.coupling):pressureTarget(event?.pressure??o.pressure??o.task?.pressure??12,o.breathing)
 const get=sample({...g,spine:{pelvis}})
 const L=flex?.lumbar??0,T=flex?.thoracic??0
 const {centres,cutAt}=sections(f,get,size,pelvis)
 const rows=levels.map((name,i)=>{
  const local=get(6*i+2),angle=pelvis+local
  const cut=cutAt(i),parts=tissue(i,L,T)
  const lift=air.pressure*10*Math.PI*size**2*Math.max(0,1-i/9)
  const pressure=lift*.04251*size
  const arms=[],ant=[],sup=[]
  atlas.caps.forEach((_,j)=>{
   const k=102+51*j+3*i,a=get(k+1),b=get(k+2)
   arms.push(get(k)*size);ant.push(Math.cos(local)*a-Math.sin(local)*b);sup.push(Math.sin(local)*a+Math.cos(local)*b)
  })
  return {name,angle,cut,parts,lift,pressure,arms,ant,sup,active:cut.moment-pressure-parts.passive}
 })
 const paths=f.personal?splitRibs(rows,atlas,get,size,pelvis):atlas
 const area=f.personal?areaScale(f.personal,o.capacityMode):archivedCapacity
 const shared=f.personal?extendTrunk(rows,paths,get,size,pelvis,limbs):[]
 const wall=f.personal?addWall(rows,paths,get,size,pelvis,air):null
 const caps=paths.caps.map((v,i)=>v*spinalScale(i,o,area,size,paths.parents?.[i])*(o.backLimit??100)/100)
 const floor=paths.caps.map((v,j)=>!wall&&[2,3,4].includes(paths.groups[j]) ? .2*v*air.active[0]/4800 : 0)
 const arms=rows[0].arms.map((_,j)=>rows.map(r=>r.arms[j]))
 if(wall)arms.forEach((v,j)=>v.push(wall.arms[j]??0))
 const block={protectedAxes:wall?['abdominalWall']:[],structural:mul(paths.caps,area),ids:caps.map((_,j)=>'spine.'+paths.groups[j]+'.'+j),axes:wall?[...levels,'abdominalWall']:levels,
  initial:o.fatigue===false?0:o.initialTrunk??0,caps,arms,region:'trunk',floor,cost:paths.caps.map(c=>Math.sqrt(1000*c)),target:rows.map(r=>r.active).concat(wall?[wall.target]:[])}
 if(shared.length){
  block.region=caps.map(()=>'trunk')
  block.passive=caps.map(()=>0)
  shared.forEach(({source,i,id})=>{
   block.ids.push(id)
   block.caps.push(source.caps[i])
   block.region.push(source.region[i])
   block.cost.push(source.cost?.[i]??(source.caps[i]||1))
   block.passive.push(source.passive?.[i]??0)
   block.floor.push(0)
  })
 }
 if(f.personal)block.bearings=rows.map(({cut,angle,parts,lift,sup},j)=>({
  site:cut.rib,angle,bias:cut.fy*Math.cos(angle)+cut.fz*Math.sin(angle)+parts.tension-lift,
  normal:sup.map(v=>-v),preload:parts.disc,core:discCore(j,size)
 }))
 if(block.bearings)block.transfer=()=>ribFreedom(block.bearings)
 return {block,finish}
 function finish(solved){
  const {forces}=solved
  const grouped=(f.personal?names:names.slice(0,8)).map(([label,id],i)=>{
   const idx=paths.groups.flatMap((g,j)=>g===i?[j]:[])
   const max=a=>Math.max(...idx.map(j=>a[j]))
   return {id,label,meshes:id?[id]:[],sum:idx.reduce((s,j)=>s+forces[j],0)/2,activation:max(solved.a),fatigue:max(solved.fatigue)}
  })
  const work=wall&&{target:wall.target,actual:dot(arms.map(a=>a[levels.length]),forces),error:solved.error[levels.length],
   shortfallN:Math.max(0,wall.target-dot(arms.map(a=>a[levels.length]),block.caps))/(.1*size)}
  if(work)work.supportedPa=work.actual/(2*Math.PI*.1**2*.3303*size**3)
  const spine={wall:work,names:grouped,air:air.pressure,gas:air,extra:event?.extra??0,unmet:Math.max(...solved.error.slice(0,levels.length).map(Math.abs)),state:solved.state}

  const report=discReport(rows,centres,solved,L,T,f.personal&&f.simulation.inverse,f.equipment?.bar?.massKg,size)
  if(o.deferred)o.deferred.set(spine,report)
  else Object.assign(spine,report())
  return spine
 }
}

// The passive moments and pressure constraints already entered recruitment.
// Only the reaction/stress projection can be deferred without changing forces.
function discReport(rows,centres,solved,L,T,inverse,kg,size){
 return ()=>{
  const {forces}=solved
  const discs=rows.map(({cut,parts,name,angle,ant,sup,lift,pressure,arms},i)=>{
   cut=ribUpdate(cut,solved.transfer?.[i])
   const compression=cut.fy*Math.cos(angle)+cut.fz*Math.sin(angle)+parts.tension-lift-dot(sup,forces)
   const shear=cut.fy*Math.sin(angle)-cut.fz*Math.cos(angle)+dot(ant,forces)
   const bearingNm=solved.offsets?.[i]??0
   const discNm=parts.disc+bearingNm
   return {name,...cut,compression,shear,tissues:parts,bearingNm,discNm,coreM:discCore(i,size),
    passive:parts.passive,pressure,muscle:dot(arms,forces),
    error:solved.error[i],stress:compression>0?stress(i,compression,discNm,(i<5?L/5:T/12)*rad,size):null}
  })
  const transfer=inverse?transferReport(inverse,kg,centres,discs):undefined
  return {discs,transfer}
 }
}
