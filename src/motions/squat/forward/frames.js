import {position as V,measures,supports} from '../../../families/lower-body/support.js'
import {atGeometry} from '../../../families/lower-body/recruit.js'
import {dynamicUpper} from '../dynamic-upper.js'
import {equilibrium} from '../../../../packages/engine/equilibrium.js'

export function poseOf(g,row){
 const hip=V(...row.hip),bar=V(...row.bar),pitch=row.pitch,toe=g.toe
 const joints={}
 for(const [i,s] of ['l','r'].entries()){
  const [H,K,A]=row.legs[i].map(p=>V(...p))
  joints[s]={H,K,A}
 }
 const pose={hip,bar,pitch,toe,rackContact:row.rack,...supports(hip,toe,pitch,bar,joints)}
 let weight=0,moment=0
 for(const [i,side] of ['l','r'].entries()){
  const c=pose.loads[side].contacts,foot=row.contacts[i]
  Object.assign(c[0],foot)
  // Distal free bodies use the measured ground wrench and signed Newton–Euler
  // loads. Map foot, shank, patella and thigh without re-adding body weight.
  for(const [j,id] of [8,6,7,5].entries())Object.assign(c[j+1],row.inertia[id+4*i-1+(row.rack?1:0)])
  pose.legs[side].cop.fromArray(foot.point)
  weight+=foot.forceN[1]
  moment+=foot.point[2]*foot.forceN[1]
 }
 Object.assign(pose.contact,{along:moment/weight/Math.cos(toe),weight})
 return pose
}

export function estimate(g,rows,optimizer,query){
 const initial=rows[0],{strength,neutral}=g.control
 return rows.map(row=>{
  const {ms,gas,r,feedback,contacts,inertia,residual,lumbar}=row
  const fail=message=>{throw Error(ms+' ms · '+message)}
  if(!residual.balanced||contacts.some(c=>c.marginN<0)||row.patches<8)fail('足底接触或动力学残差越界')
  if(Math.abs(lumbar)>.14||Math.abs(row.pitch-g.pitch)>.14||gas.slack)fail('超出小扰动范围')
  const pose=poseOf(g,row),metrics=measures(pose)
  if(Math.abs(metrics.l.kneeAngle-metrics.r.kneeAngle)>1e-5||
    Math.abs(contacts[0].forceN[1]-contacts[1].forceN[1])>1e-4)fail('双侧不对称')
  const leg=atGeometry(pose,metrics,'l',{fixedCapacity:true,optimizer})
  if(leg.error||leg.engine!=='Clarabel WASM')fail('下肢固定容量求解失败')
  const motion=(i,kg)=>({az:-inertia[i-1].forceN[2]/kg,ay:-inertia[i-1].forceN[1]/kg-9.81})
  const drive=g.control.drive*(1-r)-feedback[0]/strength
  if(drive<0||drive>1)fail('背伸能力超限')
  const rack=motion(4,row.rack?12:g.kg),arm=motion(3,g.body[2][0])
  const {result,load}=dynamicUpper({contactState:row.rack,query,leg,neutral,gas,r,drive,rack,arm,pitch:row.pitch,fail,source:'MuJoCo · 募集估计'})
  const barResidual=row.rack?.barResidual??equilibrium([inertia[3],...[load.hand,load.hand,load.back].map(f=>({
   point:row.bar,forceN:[0,f,f*rack.az/(9.81+rack.ay)]})),{
   point:row.bar,forceN:[0,0,0],coupleNm:inertia[3].coupleNm.map(x=>-x)}])
  if(!barResidual.balanced||!result.sums.every(Number.isFinite))fail('杠体或募集数值异常')
  const F=pose.contact.weight,z=pose.contact.along*Math.cos(g.toe)
  return {ms,result,metrics,bar:1000*(row.bar[2]-initial.bar[2]),pressure:gas.pressure,
   angles:[0,0,lumbar],lumbar,com:row.com-initial.com,F,z,feedback,lossNm:row.lossNm,
   rack:row.rack,method:row.rack?'mujoco-contact':'mujoco-forward',support:{contacts,residual,barResidual},raw:row}
 })
}
