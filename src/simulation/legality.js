import {gripUse} from '../biomechanics/human/distribute.js'
import {physics as P} from '../biomechanics/human/physical.js'
import {Vector3,Quaternion} from 'three'

const vec=p=>new Vector3(...p)
export function issue(f,code,entity,value,bound,unit,impact='invalid',source='simulated'){
 f.issues.push({code,entity,frame:f.index,value,bound,unit,impact,source})
}
export function geometryCheck(f,task){
 const {scale}=f.personal,bar=f.equipment.bar
 const at=k=>vec(f.joints[k].world),B=vec(bar.position)
 const shaft=new Vector3(1,0,0).applyQuaternion(new Quaternion(...bar.rotation))
 const gap=(name,x,tol=P.gapM)=>{
  if(Math.abs(x)>tol)issue(f,x>0?'separation':'penetration',name,x,tol,'m')
 }
 for(const s of ['l','r']){
  gap('foot-'+s,at('foot_'+s).y-P.ankle*scale.h-task.floorY)
  const sole=new Vector3(0,1,0).applyQuaternion(new Quaternion(...f.joints['foot_'+s].orientation))
  if(sole.y<.99)issue(f,'sole-angle','foot-'+s,sole.y,.99,'cos')
  if(task.supine)gap('pelvis-'+s,at('thigh_'+s).y-P.padY-.105*scale.h,P.padToleranceM)
 }
 if(task.headPad)gap('head',at('head').y-P.padY-.097*scale.h,P.padToleranceM)
 if(task.supine)gap('thorax',at('spine_05').y-P.padY-.075*scale.h,P.padToleranceM)
 if(f.gripGap>P.palmToleranceM)issue(f,'unreachable','palm-shaft',f.gripGap,P.palmToleranceM,'m')
 if(task.backContact){
  // Segment proxy, not a reconstruction of skin pressure.
  const a=at('spine_05'),axis=at('neck_01').sub(a),u=B.clone().sub(a)
  const d=u.clone().addScaledVector(axis,-Math.max(0,Math.min(1,u.dot(axis)/axis.lengthSq()))).length()
  const back=new Vector3(0,0,-1).applyQuaternion(new Quaternion(...f.joints.spine_05.orientation))
  if(d>.15*scale.torso||d<.035*scale.torso||u.dot(back)<=0)issue(f,'rack-gap','thorax-shaft',d,.15*scale.torso,'m')
 }
 const height=B.y-P.bar.plate/2-task.floorY,tilt=Math.abs(shaft.y)*P.plateStation
 if(height-tilt< -P.gapM)issue(f,'penetration','plates',height-tilt,-P.gapM,'m')
 if(f.contact.plateN>P.forceToleranceN&&(!task.plateSupport||height+tilt>P.gapM))
  issue(f,'unsupported-load','plates',height+tilt,P.gapM,'m','invalid',f.contact.measured?'measured':'prior')
 if(bar.centerOfMass){
  const shift=vec(bar.centerOfMass).sub(B)
  if(shift.length()>P.bar.length/2||shift.cross(shaft).length()>P.gapM)
   issue(f,'invalid-com','bar',shift.length(),P.gapM,'m')
 }
}
export function wrenchCheck(f){
 const d=f.simulation.inverse
 for(const c of [...d.contacts,d.plate,...d.grip.contacts]){
  const [x,y,z]=c.forceN
  if(!c.forceN.every(Number.isFinite))throw Error('接触力无效')
  if(c.id.startsWith('hand-')){
   const bound=f.personal.profile.gripN
   const {force:load,twist:torque}=gripUse(c)
   if(load>bound+P.forceToleranceN)issue(f,'grip-limit',c.id,load,bound,'N','partial','prior')
   if(torque>bound*P.bar.shaft/2+P.forceToleranceN)issue(f,'couple-limit',c.id,torque,bound*P.bar.shaft/2,'N·m','partial','prior')
  }else if(y< -P.forceToleranceN||Math.hypot(x,z)>P.friction*y+P.forceToleranceN)
   issue(f,'friction-or-tension',c.id,Math.hypot(x,z),P.friction*y,'N')
 }
}
export function conclude(f){
 const motor=f.simulation.motor
 if(motor){
  if(f.personal.extrapolated)issue(f,'scaling-range','model',null,null,'','approximate','prior')
  for(const s of ['l','r']){
   const gap=motor[s]?.joints?.upper_arm?.socket?.deficitN
   if(gap>.01)issue(f,'socket-support',s+'.shoulder',gap,.01,'N','approximate')
  }
  if(motor.unmet>P.supportToleranceNm)issue(f,'moment-gap','muscle',motor.unmet,P.supportToleranceNm,'N·m','partial')
  for(const s of ['l','r'])for(const axis of motor[s]?.limited??[])issue(f,'path-domain',s+'.'+axis,null,null,'','partial')
  if(Math.abs(motor.spine?.wall?.error??0)>.1)issue(f,'wall-work','wall',motor.spine.wall.error,.1,'J','partial')
  if(motor.driveGap>1e-6)issue(f,'drive-gap','motor',motor.driveGap,0,'','partial')
  if(motor.spine?.gas?.limited)issue(f,'pressure-limited','cavity',motor.spine.gas.pressurePa,motor.spine.gas.targetPa,'Pa','partial')
  if(motor.floorGap>P.forceToleranceN)issue(f,'activation-floor','muscle',motor.floorGap,0,'N','partial')
  const flex=f.columnPose?.flex
  if(flex?.thoracic>18)issue(f,'path-domain','thoracic',flex.thoracic,18,'deg','partial')
 }
 f.validity=f.error?'invalid':f.issues.some(x=>x.impact==='partial')?'partial':'experimental'
 f.feasible=f.validity==='experimental'
 const trust=f.error?'invalid':!f.feasible?'partial':f.personal.extrapolated?'unknown':'experimental'
 f.outputs={net:f.error?'invalid':'experimental',contact:f.error?'invalid':'assumed',
  tension:trust,reaction:trust,...(motor?.spine?{shoulder:f.issues.some(x=>x.code==='socket-support')?'unsupported':trust}:{}),history:f.issues.some(x=>x.code==='history-interrupted')?'interrupted':'continuous'}
 return f
}

// A prescribed planted foot is a sticking contact. A sliding task will
// require its own friction law. Never assign sticking forces to moving feet.
export function stickingCheck(f,prev,dt){
 for(const s of ['l','r']){
  const k='foot_'+s
  const delta=vec(f.joints[k].world).sub(vec(prev.joints[k].world))
  const travel=Math.hypot(delta.x,delta.z)
  if(travel>P.gapM)issue(f,'slip','foot-'+s,travel/dt,P.gapM/dt,'m/s')
 }
}
