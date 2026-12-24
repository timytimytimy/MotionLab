import {groups,properties,problem} from '../families/lower-body/recruit.js'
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
 const side=s==='l'?1:-1,at=k=>f.joints[k+'_'+s].world
 const row=k=>f.simulation.inverse.rows[k+'_'+s],M=k=>row(k).momentNm
 const H=at('thigh'),K=at('shin'),A=at('foot')
 const thigh=unit(sub(K,H)),shank=unit(sub(A,K))
 const tilt=Math.atan2(thigh[2],-thigh[1]),toe=f.toe??0
 const ankle=[Math.cos(toe),0,-side*Math.sin(toe)]
 const kneeAngle=Math.acos(Math.min(1,Math.max(-1,dot(thigh,shank))))/rad
 const bench=f.motionId==='bench'
 const q=bench?[tilt/rad-90,-Math.asin(side*thigh[0])/rad,kneeAngle,Math.atan2(-shank[2],-shank[1])/rad]:
  problem(f.simulation.chains[s],f.metrics,toe,s).q
 const leg=properties(q)
 // Positive flexion at hip, negative extension at knee in the atlas.
 const target=[-M('thigh')[0],-side*(Math.cos(tilt)*M('thigh')[2]+Math.sin(tilt)*M('thigh')[1]),
  -(row('shin').extensionNm??-dot(M('shin'),ankle)),-dot(M('foot'),ankle)]
 const restricted=groups.find(x=>x.id===o.region)?.indices??[]
 const caps=leg.capacity.map((c,i)=>c*2.5*o.power*(restricted.includes(i)&&(!o.limb||o.limb==='both'||o.limb===s)?(o.limit??100)/100:1))
 const region=leg.arms.map(a=>Math.abs(a[2])>.0001?'knee':Math.abs(a[3])>.0001?'ankle':'other')
 const lower=motor({...leg,target,caps,region},history?.lower,dt,o)
 const names=groups.map(g=>group(g.id,g.label,g.meshes,g.indices,lower))
 const joints={}
 for(const [k,cols,axis] of [['thigh',[0,1],thigh],['shin',[2],shank],['foot',[3],shank]]){
  const paths=leg.arms.flatMap((r,i)=>cols.some(j=>Math.abs(r[j])>.0001)?[[mul(axis,-1),lower.forces[i]]]:[])
  joints[k]=contact(row(k),paths)
 }

 // Shoulder muscle group lines in a moving thoracic frame. Coordinates
 // are equivalent origins relative to the shoulder centre (metres).
 const S=at('upper_arm'),E=at('forearm'),W=at('hand')
 const hum=unit(sub(E,S)),fore=unit(sub(W,E)),out=[side,0,0]
 const up=unit(sub(f.joints.neck_01.world,f.joints.spine_01.world))
 const front=unit(cross([1,0,0],up))
 const hinge=cross(hum,fore)
 const elbow=norm(hinge)>.025?unit(hinge):mul(out,bench?1:-1)
 const arms=[],lines=[],muscles=[],strength=[]
 function line(id,label,c,x,y,z,t,lever=0){
  const origin=add(add(mul(out,x),up,y),front,z)
  const insert=mul(hum,t)
  let pull=unit(sub(origin,insert))
  // A line crossing the humeral head must follow a tangent on the
  // insertion side. The axis becomes indeterminate for a central path.
  const radial=sub(origin,mul(hum,dot(origin,hum)))
  const radius=Math.min(.032,t*.8,norm(origin))
  if(dot(origin,hum)<0&&norm(radial)>1e-6&&norm(cross(insert,pull))<radius){
   const k=radius/t
   pull=add(mul(hum,-Math.sqrt(1-k*k)),unit(radial),k)
  }
  arms.push([...cross(insert,pull),lever])
  lines.push(pull);muscles.push([id,label]);strength.push(c)
 }
 line('pectoralis_major_sternocostal','胸大肌胸肋部',2000,-.13,-.07,.10,.075)
 line('pectoralis_major_clavicular','胸大肌锁骨部',1100,-.085,.012,.08,.07)
 line('deltoid_anterior','三角肌前束',1350,-.025,.025,.046,.12)
 line('deltoid_lateral','三角肌中束',1500,.038,.042,0,.12)
 line('supraspinatus','冈上肌',750,.028,.032,-.015,.052)
 line('coracobrachialis','喙肱肌',600,-.035,0,.043,.115)
 line('deltoid_posterior','三角肌后束',1250,-.05,.014,-.056,.12)
 line('latissimus_dorsi','背阔肌',2000,-.12,-.22,-.07,.065)
 line('teres_major','大圆肌',900,-.06,-.07,-.06,.057)
 line('biceps_brachii_long','肱二头肌长头',900,0,.023,.025,.07,.04)
 line('triceps_long','肱三头肌长头',1100,0,-.03,-.026,.09,-.022)
 // Rotator cuff paths wrap around the humeral head. Paired axial arms
 // keep torsion distinct from flexion even at a straight elbow.
 for(const [id,label,k] of [['subscapularis','肩胛下肌',1],['infraspinatus','冈下肌',-1]]){
  arms.push([...mul(hum,side*k*.022),0]);strength.push(1300)
  lines.push(mul(hum,-1));muscles.push([id,label])
 }
 for(const [id,label,lever,c] of [['brachialis','肱肌',.028,1200],['brachioradialis','肱桡肌',.047,450],['triceps_lateral','肱三头肌内外侧',-.021,2300]]){
  arms.push([0,0,0,lever]);strength.push(c);lines.push(null);muscles.push([id,label])
 }
 if(o.effort?.capacity<100&&['both',s].includes(o.effort.side)){
  const prefix={major:'pectoralis_major',front:'deltoid_anterior',long:'triceps_long'}[o.effort.muscle]
  if(!prefix)throw RangeError('当前肩胛肌群无独立动态力臂，请退出局部限制后重算')
  muscles.forEach(([id],i)=>{if(id.startsWith(prefix))strength[i]*=o.effort.capacity/100})
 }
 const arm=motor({arms,region:arms.map(a=>a[3]?'elbow':'shoulder'),target:[...M('upper_arm'),dot(M('forearm'),elbow)],caps:mul(strength,o.power)},history?.arm,dt,o)
 muscles.forEach(([id,label],i)=>names.push(group(id,label,id==='triceps_lateral'?[id,'triceps_medial']:[id],[i],arm)))
 joints.upper_arm=contact(row('upper_arm'),lines.flatMap((v,i)=>v?[[v,arm.forces[i]]]:[]))
 joints.forearm=contact(row('forearm'),arms.flatMap((a,i)=>a[3]?[[mul(fore,-1),arm.forces[i]]]:[]))
 const axis=unit(cross(fore,Math.abs(fore[0])<.95?out:front))
 const wrist=motor({region:'hand',arms:[[.014,.011],[.015,-.014],[-.012,.013],[-.013,-.012],[.016,0],[-.012,0]],
  caps:mul([550,650,750,500,1050,450],o.power),target:[side*dot(M('hand'),cross(axis,fore)),dot(M('hand'),axis)]},history?.wrist,dt,o)
 joints.hand=contact(row('hand'),wrist.forces.map(v=>[mul(fore,-1),v]))
 names.push(group('wristFlex','腕屈肌',['flexor_carpi_radialis','flexor_carpi_ulnaris','flexor_digitorum_profundus'],[0,1,4],wrist),
  group('wristExt','腕伸肌',['extensor_carpi_radialis_longus','extensor_carpi_radialis_brevis','extensor_carpi_ulnaris','extensor_digitorum'],[2,3,5],wrist))
 const deficits={leg:lower.unmet,arm:arm.unmet,wrist:wrist.unmet}
 return {names,joints,q,target,armError:arm.error,limited:leg.limited,deficits,unmet:Math.max(...Object.values(deficits)),
  state:{lower:lower.state,arm:arm.state,wrist:wrist.state}}
}
