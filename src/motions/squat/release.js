import {step,rotateCluster,inverseSagittal} from '../../../packages/engine/dynamics.js'
import {contact} from '../../biomechanics/human/contacts.js'
import {cavity} from '../../biomechanics/human/spine.js'
import {atGeometry,groups} from '../../families/lower-body/recruit.js'
import {rad,measures,massKg} from './geometry.js'
import {prepared} from './wasm/prepared.js'
import basis from './wasm/basis.json' with {type:'json'}

// Independent bottom trial. Hip pivot held, bar fixed to upper cluster.
// Retain the equilibrium offset between the spine and reduced body models.
export function releaseTrial(p,g,local,optimizer,loss=.2,dt=.002){
 if(!local.canCouple)throw Error('动态实验需要本机 WASM')
 if(p.shift||p.grip!==(p.rack==='high'?76:82))throw Error('请使用对称站姿和标准握距（高杠 76、低杠 82 cm）')
 if(![0,.1,.2].includes(loss)||![.002,.001].includes(dt))throw RangeError('动态参数无效')
 const {hip,bar,contact:{body},toe,pitch}=g
 const [pelvis,trunk,arms,...legs]=body
 const fixed=[pelvis,...legs].map(([kg,v])=>({kg,z:v.z,h:v.y}))
 const parts=[[massKg,bar],trunk,arms].map(([kg,v])=>[kg,v.z-hip.z,v.y-hip.y])
 const I=parts.reduce((s,[kg,x,y])=>s+kg*(x*x+y*y),0)
 const air=(r,q)=>{
  const u=.5*(1-2.5*r)
  return cavity({wall:u,diaphragm:u,floor:u,shortening:.04251*q}).pressure
 }
 const neutral={rack:p.rack,pitch:pitch/rad,pressure:air(0,0),ab:.15}
 const solver=prepared(basis),base=solver.trunk(neutral)
 if(base.error)throw Error('初始背伸能力不足')
 const strength=base.gain/base.perNm
 const abdominal=(base.drive-solver.trunk({...neutral,ab:.05}).drive)*strength
 const pressureArm=basis.spine.pr/base.perNm
 function rhs([q,v,r,b],target){
  const gravity=rotateCluster(parts,q,0,0).reduce((s,a,i)=>s+9.81*a.kg*(a.z-parts[i][1]),0)
  const lost=strength*base.drive*r-2.5*r*abdominal+(neutral.pressure-air(r,q))*pressureArm
  const feedback=Math.min((1-base.drive*(1-r))*strength,Math.max(-base.drive*(1-r)*strength,850*q+100*v))
  return [v,(gravity+lost-550*q-95*v-b)/I,(target-r)/.045,(feedback-b)/.06]
 }
 const rows=[],stride=Math.round(.02/dt)
 let state=[0,0,0,0]
 for(let i=0;i<=80*stride;i++){
  const target=i>=5*stride&&i<17.5*stride?loss:0
  if(i%stride===0){
   const [q,v,r,b]=state,alpha=rhs(state,target)[1],angle=pitch+q
   const moving=rotateCluster(parts,q,v,alpha).map(a=>({...a,z:hip.z+a.z,h:hip.y+a.h}))
   const {cop:z,vertical:F,forward}=inverseSagittal([...fixed,...moving])
   if(z===null||z/Math.cos(toe)<-.065||z/Math.cos(toe)>.185||Math.abs(forward)>F*.5)
    throw Error('足底接触超出支撑或摩擦限制 · '+i*dt+' 秒')
   const span=g.legs.l.A.x+z*Math.tan(toe)
   for(const side of ['l','r']){
    const foot=g.loads[side].contacts[0]
    foot.point=[side==='l'?span:-span,0,z]
    foot.forceN=[0,F/2,forward/2]
   }
   g.pitch=angle
   const leg=atGeometry(g,measures(g),'l',{fixedCapacity:true,optimizer})
   const [rack,,arm]=moving
   const pressure=air(r,q),drive=base.drive*(1-r)+b/strength
   const load=contact({weight:massKg*(9.81+rack.ay)})
   if(!load.closed||drive<0||drive>1)throw Error('超出杠背或背伸约束')
   // Resolve apparent gravity in torso coordinates. Hand and shoulder
   // patch share the horizontal bar load in proportion to vertical load.
   function apparent({az,ay},scale){
    const c=Math.cos(angle),s=Math.sin(angle)
    return [(s*(9.81+ay)-c*az)/scale,(-c*(9.81+ay)-s*az)/scale,0]
   }
   const upper=local.queryState({...neutral,pitch:angle/rad,pressure,ab:.15-.25*r,
    shoulder:true,hand:load.hand,patch:load.back*.01,
    armGravity:apparent(arm,9.81),barGravity:apparent(rack,9.81+rack.ay)})
   const core=upper.core?.slice()??[]
   if(core.length)for(const j of [0,5])core[j]*=drive/upper.drive
   const error=[leg.error&&'腿部募集无解',!core.length&&'躯干无解',!upper.arm&&'肩臂无解'].filter(Boolean).join(' · ')
   const sums=[...(leg.sums??Array(groups.length).fill(null)),...(core.length?core.slice(0,5):Array(5).fill(null)),...(upper.arm??Array(23).fill(null)),core[5]??null]
   rows.push({ms:rows.length*20,pitch:angle/rad,bar:1000*(rack.z-bar.z),height:rack.h,
    z,F,forward,pressure,drive,sums,error,limited:leg.limited,engine:leg.engine,residual:leg.residualNm})
  }
  if(i<80*stride)state=step(rhs,state,target,dt)
 }
 return rows
}
