import {cavity} from './spine.js'

// Linearized COM Jacobian of the supported posture. Positive flexion about
// world X. The leg chains are traversed in reverse from each contact patch.
function gradient(g,m,d,total){
 const masses=m.body_mass,y=i=>d.xipos[3*i+1]
 const moment=(a,b,h)=>{
  let r=0
  for(let i=a;i<=b;i++)r+=masses[i]*(y(i)-h)
  return r/total
 }
 const side=[5,6,8].map((j,i)=>{
  const h=[g.H,g.K,g.A][i][1]
  return moment(j,8,h)-.5*(d.subtree_com[4]-h)
 })
 return [moment(2,4,g.hip[1]),...side,...side]
}

// Local joint impedance and a lagged neuromuscular feedback approximation.
// One lumbar coordinate and bilateral hip/knee/ankle flexion. SI units.
const stiffness=[550,770,680,720,770,680,720]
const kp=[850,550,450,500,550,450,500]
const kd=[100,70,55,60,70,55,60]
export function postureControl(m,d,dt,g,{active=true,onset=.1,release=.35}={}){
 if(m.nv!==13||m.nbody!==13||g.body.length!==11)throw Error('人体模型维度不符')
 const total=m.body_mass.reduce((a,b)=>a+b,0),com=d.subtree_com[5]
 const grad=gradient(g,m,d,total)
 const initial=d.qfrc_bias.slice(6)
 // Inverse static preload only. Floor reactions are subsequently free.
 for(let j=1;j<7;j++)initial[j]+=(com-d.xanchor[(j+1)*3+2])*total*9.81/2
 const {back,ab,neutral,pressureArm}=g.control
 const feedback=new Float64Array(7),next=new Float64Array(7)
 let r=0,gas,lossNm,driveLoss
 function apply(data,i){
  const q=data.qpos,v=data.qvel,tau=data.qfrc_applied
  const target=i>=Math.round(onset/dt)&&i<Math.round(release/dt)?g.loss:0
  const u=.5*(1-2.5*r)
  gas=cavity({wall:u,diaphragm:u,floor:u,shortening:.04251*q[7]})
  driveLoss=r
  lossNm=(back-2.5*ab)*r+(neutral.pressure-gas.pressure)*pressureArm
  let balance=0
  for(let j=0;j<7;j++)balance+=grad[j]*(5000*q[j+7]+1250*v[j+6])
  for(let j=0;j<7;j++){
   const pos=q[j+7],vel=v[j+6]
   feedback[j]=next[j]
   tau[j+6]=initial[j]-stiffness[j]*pos+feedback[j]+(j===0?lossNm:0)
   if(active||!j||i<Math.round(onset/dt)){
    const command=-kp[j]*pos-kd[j]*vel-grad[j]*balance
    next[j]+=dt*(command-feedback[j])/.06
   }
  }
  r+=dt*(target-r)/.045
 }
 function output(){
  return {gas,r:driveLoss,lossNm,feedback:Array.from(feedback.slice(0,4)),com:d.subtree_com[5]-com}
 }
 return {apply,output}
}
