import {chainState} from '../../../packages/engine/planar-chain.js'
import {step,inverseSagittal} from '../../../packages/engine/dynamics.js'
import {equilibrium} from '../../biomechanics/human/reactions.js'
import {bodyProfile as m} from '../../biomechanics/human/body.js'
import {cavity} from '../../biomechanics/human/spine.js'
import {contact} from '../../biomechanics/human/contacts.js'
import {atGeometry} from '../../families/lower-body/recruit.js'
import {supports,measures,rad,massKg,position} from '../../families/lower-body/support.js'
import {prepared} from './wasm/prepared.js'
import basis from './wasm/basis.json' with {type:'json'}

const relative=([a,b,c])=>[a,b-a,c-b]
const lever=(p,o)=>[p.z-o.z,p.y-o.y]
const scaled=(p,k)=>p.map(x=>x*k)
const weight=p=>[0,-p.kg*(9.81+p.ay),-p.kg*p.az]
function air(r,q){
 const u=.5*(1-2.5*r)
 return cavity({wall:u,diaphragm:u,floor:u,shortening:.04251*q})
}

export function* freeSquat(p,g,local,optimizer,dt=.002,loss=.2){
 if(!local.canCouple)throw Error('需要站点版 WASM')
 if(p.shift||p.grip!==(p.rack==='high'?76:82))throw Error('需要对称站姿和标准握距（高杠 76、低杠 82 cm）')
 if(![0,.1,.2].includes(loss)||![.001,.002].includes(dt))throw RangeError('动态参数无效')
 const {A,K,H}=g.legs.l,shin=lever(K,A),thigh=lever(H,K)
 const [pelvis,trunk,arms]=g.contact.body
 const points=[[2*m.shin,scaled(shin,.55)],[2*m.patella,shin],[2*m.thigh,shin,scaled(thigh,.6)],
  [pelvis[0],shin,thigh],...[[massKg,g.bar],trunk,arms].map(([kg,v])=>[kg,shin,thigh,lever(v,H)])]
 const neutral={rack:p.rack,pitch:g.pitch/rad,pressure:air(0,0).pressure,ab:.15}
 const solver=prepared(basis),base=solver.trunk(neutral)
 if(base.error)throw Error('初始背伸能力不足')
 const strength=base.gain/base.perNm,ab=(base.drive-solver.trunk({...neutral,ab:.05}).drive)*strength
 const pressureArm=basis.spine.pr/base.perNm
 function evaluate(state,target,output=false){
  const q=state.slice(0,3),v=state.slice(3,6),[r,b]=state.slice(6)
  const chain=chainState(points,q,v,m.kg+massKg)
  const angles=relative(q),vel=relative(v),gas=air(r,angles[2])
  const lossNm=strength*base.drive*r-2.5*r*ab+(neutral.pressure-gas.pressure)*pressureArm
  const torque=angles.map((x,i)=>-x*[1400,950,550][i]-vel[i]*[180,130,95][i])
  torque[2]+=lossNm-b
  const balance=2400*chain.com+700*chain.speed
  const acc=chain.solve(torque.map((u,i)=>u-(torque[i+1]??0)-chain.gradient[i]*balance))
  if(!output)return [...v,...acc,(target-r)/.045,(850*angles[2]+100*vel[2]-b)/.06]
  const parts=chain.accelerate(acc)
  for(const a of parts)a.h+=A.y
  const drive=base.drive*(1-r)+(b+chain.gradient[2]*balance)/strength
  return {parts,angles,q,gas,drive,r,com:chain.com}
 }
 const stride=Math.round(.02/dt)
 let state=Array(8).fill(0)
 for(let i=0;i<=200*stride;i++){
  const target=i>=5*stride&&i<17.5*stride?loss:0
  if(i%stride===0){
   const ms=20*i/stride
   const frame=sample(g,local,optimizer,neutral,evaluate(state,target,true),ms)
   yield frame
  }
  if(i<200*stride)state=step(evaluate,state,target,dt)
 }
}

function sample(g,local,optimizer,neutral,{parts,angles,q,gas,drive,r,com},ms){
 const [shin,knee,thigh,pelvis,rack,,arm]=parts,toe=g.toe
 const fail=reason=>{throw Error(ms+' ms · '+reason)}
 if(drive<0||drive>1||gas.slack||angles.some(x=>Math.abs(x)>8*rad))fail('超出背伸、腹压或小扰动范围')
 const fixed={kg:2*m.foot,z:.06*Math.cos(toe),h:g.legs.l.A.y,az:0,ay:0}
 const {vertical:F,forward,cop:z}=inverseSagittal([...parts,fixed])
 if(z===null||z/Math.cos(toe)<-.065||z/Math.cos(toe)>.185||Math.abs(forward)>F*.5)fail('超出双足支撑或摩擦限制')
 const at=(x,p)=>position(x,p.h,p.z)
 const hip=at(0,pelvis),bar=at(0,rack),pitch=g.pitch+q[2],joints={}
 for(const side of ['l','r']){
  const {H,K,A}=g.legs[side]
  joints[side]={H:at(H.x,pelvis),K:at(K.x,knee),A}
 }
 const pose={hip,bar,pitch,toe,...supports(hip,toe,pitch,bar,joints)}
 const span=joints.l.A.x+z*Math.tan(toe)
 const contacts=[]
 for(const side of ['l','r']){
  const c=pose.loads[side].contacts
  c[0].point=[side==='l'?span:-span,0,z]
  c[0].forceN=[0,F/2,forward/2]
  contacts.push({...c[0],id:'foot-'+side,marginN:(F*.5-Math.abs(forward))/2})
  ;[shin,knee,thigh].forEach((a,i)=>{c[i+2].forceN=scaled(weight(a),.5)})
  pose.legs[side].cop.fromArray(c[0].point)
 }
 Object.assign(pose.contact,{along:z/Math.cos(toe),weight:F})
 const residual=equilibrium([...contacts,...parts.concat(fixed).map(a=>({point:[0,a.h,a.z],forceN:weight(a)}))])
 const metrics=measures(pose)
 const leg=atGeometry(pose,metrics,'l',{fixedCapacity:true,optimizer})
 if(leg.error||leg.engine!=='Clarabel WASM')fail('下肢固定容量求解失败')
 const load=contact({weight:massKg*(9.81+rack.ay)})
 if(!load.closed)fail('杠背失去接触')
 const direction=({az,ay},scale)=>{
  const c=Math.cos(pitch),s=Math.sin(pitch)
  return [(s*(9.81+ay)-c*az)/scale,(-c*(9.81+ay)-s*az)/scale,0]
 }
 const upper=local.queryState({...neutral,pitch:pitch/rad,pressure:gas.pressure,ab:.15-.25*r,
  shoulder:true,hand:load.hand,patch:load.back*.01,
  armGravity:direction(arm,9.81),barGravity:direction(rack,9.81+rack.ay)})
 if(!upper?.core||!upper.arm||!(upper.drive>0))fail('肩臂或躯干无解')
 const core=upper.core.slice()
 for(const j of [0,5])core[j]*=drive/upper.drive
 const upperForces=[...core.slice(0,5),...upper.arm]
 const result={...leg,upperForces,sums:[...leg.sums,...upperForces],mf:core[5],backDrive:drive,backCap:1,
  link:{load,air:gas},hasArm:true,upperSource:'三关节动态 · WASM'}
 const barResidual=equilibrium([{point:bar.toArray(),forceN:weight(rack)},...[load.hand,load.hand,load.back].map(f=>({
  point:bar.toArray(),forceN:[0,f,f*rack.az/(9.81+rack.ay)]}))])
 if(!residual.balanced||!barResidual.balanced)fail('动力学残差超限')
 return {ms,pose,metrics,result,angles,com,bar:(bar.z-g.bar.z)*1000,z,F,pressure:gas.pressure,
  support:{contacts,residual,barResidual}}
}
