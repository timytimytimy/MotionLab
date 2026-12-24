import {barSupport} from '../../../biomechanics/human/bar-support.js'
import {simulate} from '../../../../packages/backend-mujoco/index.js'
import {scene} from '../../../biomechanics/human/stance-scene.js'
import {postureControl} from '../../../biomechanics/human/posture-control.js'
import {equilibrium} from '../../../../packages/engine/equilibrium.js'

const vec=(a,i)=>Array.from(a.subarray(3*i,3*i+3))
export function run(mj,g,{dt=.001,tc=.01,active=true,duration=4}={}){
 if(![.0005,.001,.002].includes(dt)||!(tc>=.006&&tc<=.02))throw RangeError('无效的步长或接触参数')
 const support=g.support?barSupport(g,g.support):null,extra=support?1:0
 return simulate(mj,scene(g,dt,tc,support),{
  period:.02,settle:2.5,duration,
  bind(m,d,step){
   const {apply,output}=postureControl(m,d,step,g,{active})
   function sample(data,time,acceleration){
    const origin=vec(data.subtree_com,1)
    const contacts=[8+extra,12+extra].map((id,i)=>{
     const [mx,my,mz,x,y,z]=data.cfrc_ext.subarray(6*id,6*id+6)
     if(y<1)throw Error('足底离地，停止对称支撑分析')
     // cfrc_ext uses the whole tree COM as its moment reference.
     const point=[origin[0]+(mz-origin[1]*x)/y,0,origin[2]-(mx+origin[1]*z)/y]
     const spin=my-(point[2]-origin[2])*x+(point[0]-origin[0])*z
     return {id:'foot-'+(i?'r':'l'),point,forceN:[x,y,z],coupleNm:[0,spin,0],marginN:.5*y-Math.hypot(x,z)}
    })
    const inertia=[]
    for(let i=1;i<m.nbody;i++){
     const a=acceleration(i),mass=m.body_mass[i]
     // Symmetric trial, rotations about x only. Reject off-axis motion.
     if(Math.abs(a[1])+Math.abs(a[2])>1e-5)throw Error('超出对称屈伸模型范围')
     inertia.push({point:vec(data.xipos,i),forceN:[-mass*a[3],-mass*a[4],-mass*a[5]],
      coupleNm:[-m.body_inertia[i*3]*a[0],0,0]})
    }
    const residual=equilibrium([...contacts,...inertia])
    const x=data.xpos,R=data.xmat
    const angle=Math.atan2(R[25],R[22])
    const bar=vec(x,4)
    const rack=support?.measure(data,origin,bar,angle,inertia)
    return {ms:Math.round(time*1000),...output(),contacts,inertia,residual,
     hip:vec(x,1),bar,rack,legs:[5+extra,9+extra].map(i=>[vec(x,i),vec(x,i+1),vec(x,i+3)]),
     pitch:g.pitch+angle,lumbar:data.qpos[7],patches:data.ncon}
   }
   return {apply(data,i){apply(data,i);support?.apply(data,i*step)},sample}
  }
 })
}
