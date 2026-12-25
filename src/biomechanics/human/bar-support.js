// Free sagittal section of a bar. The two sliders span the plane in the
// moving back frame. They have no stops, springs or prescribed trajectories.
// Gravity, grip and contact determine each coordinate. SI throughout.
import {barSize} from '../barbell.js'
import {equilibrium} from '../../../packages/engine/equilibrium.js'
const radius=barSize.shaft/2,rolling=.00002,bearing=.035
const list=v=>v.join(' ')
export function barSupport(g,{mu=.45,grip=1,tc=.008,slope}={}){
 const high=g.control.neutral.rack==='high'
 slope??=-2.5*Math.PI/180
 if(![.01,.06,.45].includes(mu)||![1,.45,0].includes(grip)||!(tc>=.006&&tc<=.01)||
    !(Math.abs(slope)<.19)||g.kg!==100)throw Error('超出已验证的杠背接触条件')
 const n=[0,Math.cos(slope),Math.sin(slope)],t=[0,-n[2],n[1]]
 const p=g.bar.map((v,i)=>v-g.hip[i])
 const span=high?.38:.41
 let pads='',shaft='',pairs=''
 for(const s of [-1,1]){
  const pos=p.map((v,i)=>v-(radius+.018)*n[i]+(i?0:s*.11))
  pads+='<geom name="p'+s+'" type="box" pos="'+list(pos)+'" quat="'+Math.cos(slope/2)+' '+Math.sin(slope/2)+' 0 0" size=".045 .018 .06" contype="0" conaffinity="0"/>'
  shaft+='<geom name="s'+s+'" type="sphere" pos="'+s*.11+' 0 0" size="'+radius+'" contype="0" conaffinity="0"/>'
  pairs+='<pair geom1="p'+s+'" geom2="s'+s+'" condim="6" friction="'+list([mu,mu,.0001,rolling,rolling])+'" solref="'+tc+' 1" solimp=".95 .99 .001"/>'
 }
 const xml=pads+'<body name="bar" pos="'+list(p)+'"><inertial pos="0 0 0" mass="12" diaginertia=".0013 2 2"/>'+shaft+
  '<joint type="slide" axis="'+list(n)+'"/><joint type="slide" axis="'+list(t)+'"/><joint axis="1 0 0"/>'+
  '<body name="plates"><joint axis="1 0 0" damping="'+bearing+'"/><inertial pos="0 0 0" mass="88" diaginertia="1.9587 62 62"/></body></body>'
 // Equal and opposite wrenches on shaft and torso via relative coordinates.
 // Symmetric hands at +/- span. Off-axis moments cancel in this model.
 function apply(d,time){
  const q=d.qpos,v=d.qvel
  if(Math.abs(q[9])>.025||q[8]>.001)throw Error('杠体移出上背支撑范围，终止试验')
  const level=grip+(1-grip)*Math.exp(-Math.max(0,time-.1)/.06)
  const hn=level*(-5-2000*q[8]-80*v[7])
  const ht=level*(-g.kg*9.81*n[2]/2-9000*q[9]-450*v[8])
  const torque=level*(-4*q[10]-.054*v[9])
  const scale=2/Math.max(1,Math.hypot(hn,ht,torque/radius)/100)
  d.qfrc_applied[7]=scale*hn
  d.qfrc_applied[8]=scale*ht
  d.qfrc_applied[9]=scale*torque
 }
 function measure(d,origin,bar,angle,inertia){
  // cfrc_ext contains the contact wrench only. The symmetric resultant
  // acts at the midpoint of soft contact, not at the bar centre.
  if(d.ncon!==10)throw Error('杠背或足底接触丢失')
  const c=Math.cos(angle+slope),s=Math.sin(angle+slope)
  const [mx,,,fx,fy,fz]=d.cfrc_ext.subarray(24,30)
  const normal=c*fy+s*fz,tangent=c*fz-s*fy
  const a=d.qpos[8],travel=d.qpos[9],roll=d.qpos[10]
  const lever=radius+a/2
  const frictionMoment=-lever*tangent
  const rollingMoment=mx-(bar[1]-origin[1])*fz+(bar[2]-origin[2])*fy-frictionMoment
  const cone=Math.hypot(tangent/mu,rollingMoment/rolling)
  if(!(normal>0&&cone<=normal+1e-5))throw Error('杠背接触超出摩擦锥')
  const patch={point:[0,bar[1]-lever*c,bar[2]-lever*s],forceN:[fx,fy,fz],coupleNm:[rollingMoment,0,0]}
  const [hn,ht,torque]=Array.from(d.qfrc_applied.subarray(7,10),x=>x/2)
  const hands=[1,-1].map(sign=>({point:[sign*span,bar[1],bar[2]],forceN:[0,c*hn-s*ht,s*hn+c*ht],coupleNm:[torque,0,0]}))
  const bearingMoment=bearing*d.qvel[10]
  const net=frictionMoment+rollingMoment+2*torque+bearingMoment
  const barResidual=equilibrium([patch,...hands,inertia[3],inertia[4]])
  if(!barResidual.balanced||Math.abs(net+inertia[3].coupleNm[0])>1e-6||
    Math.abs(inertia[4].coupleNm[0]-bearingMoment)>1e-6)throw Error('杠轴或杠片力矩不平衡')
  return {a,travel,roll,slip:travel-radius*roll,plate:angle+roll+d.qpos[11],shaft:angle+roll,
   normal,tangent,frictionMoment,rollingMoment,bearingMoment,net,mu,grip,ratio:Math.abs(tangent)/(normal*mu),
   hn,ht,torque,patch,hands,barResidual,slope,localAngle:slope-g.pitch,forceY:fy+2*hands[0].forceN[1],forceZ:fz+2*hands[0].forceN[2]}
 }
 return {xml,contact:'<contact>'+pairs+'</contact>',apply,measure}
}
