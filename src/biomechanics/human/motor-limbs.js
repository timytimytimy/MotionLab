import {pectoralPaths} from './pectoral.js'
import {armFrame,centreState,centreOffset} from './shoulder-frame.js'
import {capsuleReserve} from './capsule.js'
import {loadAxes} from './load-axes.js'
import {archivedCapacity} from '../../legacy/v71.js'
import {cuffPaths,elbowGeometry,wristPaths,wristRotation} from './upper-paths.js'
import {elasticLeg} from './leg/contractile.js'
import {patellarTransfer,extensorIds} from './leg/patella.js'
import {hipDrive,voluntaryHip} from "./hip-dynamometry.js"
import {calibration,legStrength,areaScale,upperStrength} from './strength.js'
import offsets from './offsets.json' with {type:'json'}
import {bodyProfile} from '../../human/body.js'
import {Vector3,Quaternion} from 'three'
const bind=bodyProfile().axes
import {physics,elbowCapacity} from './physical.js'
import {scaledLeg} from './leg/scaled.js'
import {socket,socketForce,headPath,routeRadius,socketCone} from './socket.js'
import {series} from '../../../packages/engine/system.js'
import {anatomy} from './body-spec.js'
import {bundles,groups,properties,problem} from './leg/index.js'
import {add,sub,mul,norm,dot,cross,unit,motor} from './motor.js'

const rad=Math.PI/180
// The joint force is the proximal wrench on the distal body. Remove
// muscle pulls acting on that same body. For paths without a 3D line of
// action the axis approximation is reported separately from the net load.
function contact(row,lines){
 const muscleN=lines.reduce((s,[dir,f])=>add(s,dir,f),[0,0,0])
 const reactionN=sub(row.forceN,muscleN)
 return {reactionN,muscleN,total:norm(reactionN),net:row.forceN}
}
function group(id,label,meshes,indices,result){
 const sum=indices.reduce((s,i)=>s+result.forces[i],0)
 const max=a=>Math.max(...indices.map(i=>a[i]))
 return {id,label,meshes,sum,activation:max(result.a),fatigue:max(result.fatigue)}
}
export function limb(f,s,o,history,dt){
 const {blocks,finish}=prepareLimb(f,s,o)
 return finish(...blocks.map((b,i)=>motor(b,history?.[['lower','arm','wrist'][i]],dt,o)))
}
export function prepareLimb(f,s,o){
 const {side,at,row,M,thigh,shank,tilt,toe,target,S,E,W,hum,fore,out,elbowNm}=loadAxes(f,s,o.task?.supine)
 const kneeAngle=Math.acos(Math.min(1,Math.max(-1,dot(thigh,shank))))/rad
 const supine=o.task?.supine
 const q=f.personalQ?.[s]??(supine?[tilt/rad-90,-Math.asin(side*thigh[0])/rad,kneeAngle,Math.atan2(-shank[2],-shank[1])/rad]:
  problem(f.simulation.chains[s],f.metrics,toe,s).q)
 const scale=f.personal?.scale
 const leg=scale?{arms:[],capacity:[],passive:[],pathLengths:[]}:properties(q,o.unified)
 const scaled=scale&&scaledLeg(leg,q,scale)
 const attachments=scaled?.points
 // Positive flexion at hip, negative extension at knee in the atlas.
 const restricted=groups.find(x=>x.id===o.region)?.indices??[]
 if(o.limit<100&&!restricted.length)throw Error('未识别的肌群限制')
 const caps=leg.capacity.map((c,i)=>c*(scaled?1:archivedCapacity)*o.power*(restricted.includes(i)&&(!o.limb||o.limb==='both'||o.limb===s)?(o.limit??100)/100:1))
 const region=leg.arms.map(a=>Math.abs(a[2])>.0001?'knee':Math.abs(a[3])>.0001?'ankle':'other')
 // Shoulder muscle group lines in a moving thoracic frame. Coordinates
 // are equivalent origins relative to the shoulder centre (metres).
 const up=unit(sub(f.joints.neck_01.world,f.joints.spine_01.world))
 const front=unit(cross([1,0,0],up))
 // Retain humeral twist, including when elbow flexion approaches zero.
 const frame=scale&&armFrame(f.joints,s,hum)
 const anterior=frame?.anterior??front
 const lateral=frame?.lateral??mul(cross(anterior,hum),side)
 const thorax=scale&&sub(add(f.joints.spine_05.world,new Vector3(...sub(bind['upper_arm_'+s].position,bind.spine_05.position))
  .applyQuaternion(new Quaternion(...f.joints.spine_05.orientation)).multiplyScalar(scale.shoulder).toArray()),S)
 const socketFrame=scale&&socket(f.joints,s,scale.shoulder)
 const delta=scale?centreOffset(socketFrame,f.simulation.headHistory?.[s]):[0,0,0]
 // Transport the cut from the measured anatomical centre to the current
 // pressure centre. All proximal (not humeral) stations move by -delta.
 const shoulderMoment=sub(M('upper_arm'),cross(delta,row('upper_arm').forceN))
 // Scapular origins follow the scapula. A clavicular origin also moves
 // with the sternoclavicular joint. Thoracic origins stay on the chest.
 function boneOrigin(bone,origin){
  const k=bone==='spine_05'?bone:bone+'_'+s
  const offset=mul(sub(bind['upper_arm_'+s].position,bind[k].position),scale.shoulder)
  const r=new Vector3(...add(offset,origin)).applyQuaternion(new Quaternion(...f.joints[k].orientation))
  return sub(add(f.joints[k].world,r.toArray()),S)
 }
 const arms=[],pathLengths=[],lines=[],muscles=[],strength=[],cuffs=[]
 const bend=Math.acos(Math.max(-1,Math.min(1,dot(hum,fore))))/rad
 const elbowMap=scale&&elbowGeometry(bend,scale)
 const relative=scale&&wristRotation(f.joints,s)
 const wristRoutes=scale&&wristPaths(relative,fore,axisForWrist(),side,scale)
 function axisForWrist(){return unit(cross(fore,Math.abs(fore[0])<.95?out:front))}
 function line(id,label,c,x,y,z,t,lever=0){
  if(scale&&(id==='supraspinatus'||id.startsWith('pectoralis_major')))return
  if(scale){
   x*=scale.shoulder;y*=scale.torso;z*=scale.shoulder;t*=scale.upper;lever*=scale.lower
  }
  let origin=add(add(mul(out,x),up,y),front,z)
  let insert=mul(hum,t)
  if(scale){
   if(id==='latissimus_dorsi')origin=add(origin,thorax)
   else if(id==='deltoid_anterior')origin=boneOrigin('clavicle',[x*side,y,z])
   else origin=new Vector3(side*x,y,z).applyQuaternion(new Quaternion(...f.joints['scapula_'+s].orientation)).toArray()
   const [a,b]=offsets[id]??[0,0]
   insert=add(add(insert,anterior,a*scale.upper),lateral,b*scale.upper)
  }
  if(scale)origin=sub(origin,delta)
  if(scale)attachments[id]=[['shoulder',...origin],['shoulder',...insert]]
  let pull=unit(sub(origin,insert)),lineOfAction
  // A line crossing the humeral head must follow a tangent on the
  // insertion side. The axis becomes indeterminate for a central path.
  const radial=sub(origin,mul(hum,dot(origin,hum)))
  const radius=Math.min(scale?routeRadius(id)*scale.shoulder:.032,t*.8,norm(origin))
  if(o.unified){
   const route=headPath(origin,insert,radius)
   if(scale)lineOfAction=route.line
   pull=route.pull;pathLengths.push(route.length)
  }else if(dot(origin,hum)<0&&norm(radial)>1e-6&&norm(cross(insert,pull))<radius){
   const k=radius/t
   pull=add(mul(hum,-Math.sqrt(1-k*k)),unit(radial),k)
  }
  if(elbowMap?.[id]){
   lever=elbowMap[id].arm
   // A single path through a proximal guide. The elbow integrates
   // distal excursion, keeping a single tension and activation state.
   pathLengths[pathLengths.length-1]+=elbowMap[id].length-t
  }
  arms.push([...cross(insert,pull),lever])
  lines.push(lineOfAction??pull);muscles.push([id,label]);strength.push(c)
 }
 const pec=scale?pectoralPaths(s,scale,hum,anterior,lateral,(bone,v)=>sub(boneOrigin(bone,v),delta)):[]
 for(const p of pec){
  p.index=arms.length
  attachments[p.id]=[['shoulder',...p.start],['shoulder',...p.origin],['shoulder',...p.insert]]
  arms.push([...p.arm,0]);strength.push(p.F);pathLengths.push(p.length)
  lines.push(p.line);muscles.push([p.id,p.label])
 }
 for(const definition of anatomy.shoulder)line(...definition)
 if(scale){
  const [id,label]=['biceps_brachii_short','肱二头肌短头']
  line(id,label,elbowCapacity[id],-.025,-.005,.035,.07,.04)
  for(const p of cuffPaths(f.joints,s,scale,hum,anterior,lateral,delta)){
   cuffs.push({...p,index:arms.length})
   attachments[p.id]=[['scapula',...p.origin],['humerus',...p.insert]]
   arms.push([...p.arm,0]);strength.push(p.F);pathLengths.push(p.length)
   lines.push(p.line);muscles.push([p.id,p.label])
  }
 }
 // Rotator cuff paths wrap around the humeral head. Paired axial arms
 // keep torsion distinct from flexion even at a straight elbow.
 if(!scale)for(const [id,label,k] of [['subscapularis','肩胛下肌',1],['infraspinatus','冈下肌',-1]]){
  arms.push([...mul(hum,side*k*.022*(scale?.shoulder??1)),0]);strength.push(1300)
  lines.push(mul(hum,-1));muscles.push([id,label])
 }
 for(const [id,label,lever] of [['brachialis','肱肌',.028],['brachioradialis','肱桡肌',.047],['triceps_lateral','肱三头肌内外侧',-.021]]){
  if(scale)pathLengths.push(elbowMap[id].length)
  arms.push([0,0,0,elbowMap?.[id]?.arm??lever]);strength.push(elbowCapacity[id]);lines.push(null);muscles.push([id,label])
 }
 const structural=scale?mul(strength,areaScale(f.personal,o.capacityMode)):undefined
 if(o.effort?.capacity<100&&['both',s].includes(o.effort.side)){
  const prefix={major:'pectoralis_major',front:'deltoid_anterior',long:'triceps_long'}[o.effort.muscle]
  if(!prefix)throw RangeError('当前肩胛肌群无独立动态力臂，请退出局部限制后重算')
  muscles.forEach(([id],i)=>{if(id.startsWith(prefix))strength[i]*=o.effort.capacity/100})
 }
 const axis=axisForWrist()

 const tag=id=>s+'.'+id
 const elastic=o.unified&&!scaled?bundles.map((k,i)=>series(scaled?
  anatomy.tendons[k].map((x,j)=>j===1||j===2?x*scaled.ratios[i]:x):anatomy.tendons[k],archivedCapacity*o.power,o.strain??.04)):null
 const lowerBlock={...leg,target,region,elastic,caps:elastic?caps.map((c,i)=>c*elastic[i].gain):caps,
  axes:['hip','adduction','knee','ankle'].map(tag),ids:bundles.map(tag)}
 let hipTest
 if(scaled){
  const factors=legStrength(f.personal,o)
  const factor=i=>factors[i]*(restricted.includes(i)&&(!o.limb||o.limb==='both'||o.limb===s)?(o.limit??100)/100:1)
  // Strength changes active force, never passive material or tendon modulus.
  Object.assign(lowerBlock,elasticLeg(leg,scaled,1,factor,o.weighting,areaScale(f.personal,o.capacityMode)))
  if(o.tests?.hip){
   const measured=voluntaryHip(o.tests.hip,q[0],q[2])
   hipTest=hipDrive(lowerBlock,calibration(f.personal,o.capacityMode).hipMVC.indices,measured)
  }
 }
 if(o.unified&&o.weakSide===s)for(let i=0;i<strength.length;i++)strength[i]*=1-o.weakness
 const fit=scale&&upperStrength(f.personal,o)
 const armBlock={structural,pathLengths,ids:muscles.map(([id])=>tag(id)),axes:['shoulderX','shoulderY','shoulderZ','elbow'].map(tag),
  arms,region:arms.map(a=>a[3]?'elbow':'shoulder'),target:[...shoulderMoment,elbowNm],caps:strength.map((v,i)=>v*(fit?fit.arm(muscles[i][0]):o.power))}
 if(scale){
  armBlock.contact=socketCone(socketFrame,row('upper_arm').forceN,lines)
  armBlock.reserveN=capsuleReserve(socketFrame)
 }
 const wristBlock={ids:Array.from({length:6},(_,i)=>tag('wrist'+i)),axes:['wristX','wristY'].map(tag),
  region:'hand',arms:[[.014,.011],[.015,-.014],[-.012,.013],[-.013,-.012],[.016,0],[-.012,0]],
  caps:mul([550,650,750,500,1050,450],o.power),target:[side*dot(M('hand'),cross(axis,fore)),dot(M('hand'),axis)]}
 if(scale){
  wristBlock.ids=wristRoutes.map(v=>tag(v.name))
  wristBlock.pathLengths=wristRoutes.map(v=>v.length)
  wristBlock.arms=wristRoutes.map(v=>v.arms)
  wristBlock.caps=wristRoutes.map(v=>v.cap*fit.wrist(v.name))
  for(const v of wristRoutes)attachments[v.name]=v.points
  if(o.weighting!=='activation'){
   armBlock.cost=armBlock.caps.map(c=>c?Math.sqrt(1000*c):1)
   wristBlock.cost=wristBlock.caps.map(c=>Math.sqrt(1000*c))
  }
  if(bend>160.001)leg.limited.push('elbow_flexion')
 }
 return {blocks:[lowerBlock,armBlock,wristBlock],finish}
 function finish(lower,arm,wrist){
  const names=groups.map(g=>group(g.id,g.label,g.meshes,g.indices,lower))
  const joints={}
  const axial=cross(thigh,shank)
  const transverse=norm(axial)>.01?unit(axial):unit(sub([1,0,0],mul(thigh,thigh[0])))
  const proximal=mul(thigh,-1),forward=cross(transverse,proximal)
  const world=([x,y,z])=>add(add(mul(forward,x),proximal,y),transverse,side*z)
  const need=f.simulation.inverse.needs?.find(c=>c.id==='knee_'+s)?.forceN??[0,0,0]
  const patella=scaled&&patellarTransfer(scaled.paths,lower.forces,world,need)
  if(patella&&!patella.valid)leg.limited.push('patella')
  for(const [k,cols,axis] of [['thigh',[0,1],thigh],['shin',[2],shank],['foot',[3],shank]]){
   const level={thigh:0,shin:1,foot:2}[k]
   const paths=leg.arms.flatMap((r,i)=>{
    if(level===1&&patella?.valid&&extensorIds.includes(bundles[i]))return []
    const dir=scaled?.paths[bundles[i]].cuts[level]
    if(scaled)return dir?[[world(dir),lower.forces[i]]]:[]
    return cols.some(j=>Math.abs(r[j])>.0001)?[[mul(axis,-1),lower.forces[i]]]:[]
   })
   if(level===1&&patella?.valid){
    paths.push([patella.distal,1])
    joints[k]=contact({forceN:sub(row(k).forceN,need)},paths)
   }else joints[k]=contact(row(k),paths)
  }

  muscles.forEach(([id,label],i)=>{
   if(!cuffs.some(c=>c.id===id))names.push(group(id,label,id==='triceps_lateral'?[id,'triceps_medial']:[id],[i],arm))
  })
  for(const id of new Set(cuffs.map(c=>c.group))){
   const paths=cuffs.filter(c=>c.group===id)
   names.push(group(id,paths[0].label,[id],paths.map(c=>c.index),arm))
  }
  if(pec.length){
   const upper=names.find(x=>x.id==='pectoralis_major_sternocostal')
   const lower=names.splice(names.findIndex(x=>x.id==='pectoralis_major_abdominal'),1)[0]
   upper.sum+=lower.sum;upper.meshes.push(lower.id)
   upper.activation=Math.max(upper.activation,lower.activation)
   upper.fatigue=Math.max(upper.fatigue,lower.fatigue)
  }
  joints.upper_arm=contact(row('upper_arm'),lines.flatMap((v,i)=>v?[[v,arm.forces[i]]]:[]))
  if(scale)joints.upper_arm.socket={...socketFrame,...socketForce(socketFrame,joints.upper_arm.reactionN)}
  if(scale)joints.upper_arm.pectoral=pec.map(p=>({id:p.id,forceN:arm.forces[p.index],length:p.length,arm:p.arm}))
  if(scale)joints.upper_arm.centre=centreState(joints.upper_arm.socket,frame,S,delta)
  if(scale)joints.upper_arm.cuffN=cuffs.reduce((v,c)=>add(v,lines[c.index],arm.forces[c.index]),[0,0,0])
  joints.forearm=contact(row('forearm'),arms.flatMap((a,i)=>a[3]?[[mul(fore,-1),arm.forces[i]]]:[]))
  joints.hand=contact(row('hand'),wrist.forces.map(v=>[mul(fore,-1),v]))
  names.push(group('wristFlex','腕屈肌',['flexor_carpi_radialis','flexor_carpi_ulnaris','flexor_digitorum_profundus'],[0,1,4],wrist),
   group('wristExt','腕伸肌',['extensor_carpi_radialis_longus','extensor_carpi_radialis_brevis','extensor_carpi_ulnaris','extensor_digitorum'],[2,3,5],wrist))
  const routing=scaled&&Object.fromEntries(bundles.flatMap((name,i)=>{
   const p=scaled.paths[name]
   return p.branch||p.seam?[[name,{branch:p.branch,sided:p.sided,wraps:p.contacts.map(c=>({id:c.key,forceN:mul(world(c.perN),lower.forces[i])}))}]]:[]
  }))
  const fibers=lower.tissue&&Object.fromEntries(bundles.map((k,i)=>[k,lower.tissue[i]]))
  if(lower.tissue?.some(t=>t.outside||Math.abs(t.errorN)>.01))leg.limited.push('equilibrium')
  const deficits={leg:lower.unmet,arm:arm.unmet,wrist:wrist.unmet}
  return {...(scale?{attachments,routing,patella,fibers,hipTest}:{}),names,joints,q,target,armError:arm.error,limited:leg.limited,deficits,unmet:Math.max(...Object.values(deficits)),
   state:{lower:lower.state,arm:arm.state,wrist:wrist.state}}
 }
}
