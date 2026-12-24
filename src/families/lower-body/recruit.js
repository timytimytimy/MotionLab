import highHip from './hip-high.json' with {type:'json'}
import rectus from './rectus.json' with {type:'json'}
import knee from './knee.json' with {type:'json'}
import atlas from './physiology.json' with {type:'json'}
import {canMatch,capacityOptions,recruitMuscles} from '../../simulation/recruitment.js'
import {resolveLoads} from '../../simulation/kernel.js'
import {rad,lateral} from './support.js'

export const bundles=atlas.blocks.flatMap(b=>b.names)
export const groups=[
 ['glute','臀大肌','glmax1 glmax2 glmax3','gluteus_maximus'],
 ['quad','股四头肌','recfem vasint vaslat vasmed','rectus_femoris vastus_intermedius vastus_lateralis vastus_medialis'],
 ['ham','腘绳肌群','bflh bfsh semimem semiten','biceps_femoris_long biceps_femoris_short semimembranosus semitendinosus'],
 ['add','大收肌','addmagDist addmagIsch addmagMid addmagProx','adductor_magnus'],
 ['med','臀中肌','glmed1 glmed2 glmed3','gluteus_medius'],
 ['calf','腓肠肌','gasmed gaslat','gastrocnemius_medial gastrocnemius_lateral'],
 ['sole','比目鱼肌','soleus','soleus'],
 ['adductors','长短收肌','addlong addbrev','adductor_longus adductor_brevis'],
 ['minimus','臀小肌','glmin1 glmin2 glmin3','gluteus_minimus'],
 ['flexors','髂腰肌','iliacus psoas','iliacus psoas_major'],
 ['anterior','胫骨前肌','tibant','tibialis_anterior'],
 ['grac','股薄肌','grac','gracilis'],
 ['sart','缝匠肌','sart','sartorius'],
 ['tfl','阔筋膜张肌','tfl','tensor_fasciae_latae'],
 ['piri','梨状肌','piri','piriformis'],
 ['post','胫骨后肌','tibpost','tibialis_posterior'],
 ['fib','腓骨长短肌','perlong perbrev','fibularis_longus fibularis_brevis'],
 ['ext','趾伸肌群','edl ehl','extensor_digitorum_longus extensor_hallucis_longus'],
 ['toeFlex','趾屈肌群','fdl fhl','flexor_digitorum_longus flexor_hallucis_longus']
].map(([id,label,names,meshes])=>({id,label,indices:names.split(' ').map(k=>bundles.indexOf(k)),meshes:meshes.split(' ')}))

// OpenSim changes the rectus path branch at hip 120°, knee 140°.
// Interpolating through that endpoint reverses its knee leverage well
// before 140°. Substitute the last continuous native sample at 139°.
if(rectus.sha256!==atlas.sha256||knee.sha256!==atlas.sha256)throw Error('下肢模型版本不一致')
const blocks=atlas.blocks.map(block=>{
 const j=block.names.indexOf('recfem')
 if(j<0)return block
 const data=block.data.slice(),width=block.names.length*5
 for(let a=0;a<8;a++){
  const start=((14*8+a)*15+14)*width+j*5
  const edge=rectus.data[a]
  if(data[start+2]>0&&edge[2]<0)data.splice(start,5,...edge)
 }
 return {...block,data}
})

// Interpolate anatomical properties, not tension results. The table stores
// only the coordinates a path crosses, in itertools.product order.
const extension=blocks.map((block,i)=>{
 if(i>1)return block
 const last=block.data.length/15
 return {...block,data:[...block.data.slice(-2*last,-last),...block.data.slice(-last),...highHip[i]]}
})
export function properties(q,extended=false){
 const limited=[]
 const axis=([lo,hi,step],i)=>{
  const v=Math.min(hi,Math.max(lo,q[i]))
  if(Math.abs(q[i]-v)>.001&&!limited.includes(atlas.axes[i]))limited.push(atlas.axes[i])
  const t=(v-lo)/step,n=(hi-lo)/step+1,a=Math.min(n-2,Math.floor(t))
  // Cubic Hermite with centred slopes and one-sided quadratic end slopes.
  // Keep coordinates inside the sampled domain. Never extrapolate the hip.
  const u=t-a,b=u*(1-u)**2,c=-u*u*(1-u),h=u*u*(3-2*u)
  const weights=[-b/2,1-h-c/2,h+b/2,c/2]
  if(a===0){weights[0]=0;weights[1]-=1.5*b;weights[2]+=1.5*b;weights[3]-=.5*b}
  if(a===n-2){weights[3]=0;weights[0]+=.5*c;weights[1]-=1.5*c;weights[2]+=1.5*c}
  return {a,n,weights}
 }
 const high=extended&&q[0]>120
 const normal=atlas.grids.map((grid,i)=>axis(high&&i===0?[120,135,5]:grid,i))
 if(high){
  // One-sided Hermite at the native 120 degree boundary.
  normal[0].a++
  normal[0].n=6
 }
 if(q[0]>110&&q[2]>139&&!limited.includes(atlas.axes[2]))limited.push(atlas.axes[2])
 const arms=[],capacity=[],passive=[]
 for(const block of high?extension:blocks){
  const dense=block.indices.length===1&&block.indices[0]===2
  const {indices,names,data}=dense?knee.blocks[0]:block
  const axes=dense?[null,null,axis(knee.grids[2],2)]:normal
  const k=indices.length,stride=(k+2)*names.length
  const values=new Float64Array(stride)
  for(let mask=0;mask<1<<(2*k);mask++){
   let start=0,weight=1
   for(let j=0;j<k;j++){
    const {a,n,weights}=axes[indices[j]],bit=(mask>>(2*j))&3
    start=start*n+a+bit-1;weight*=weights[bit]
   }
   if(weight)for(let i=0;i<stride;i++)values[i]+=weight*data[start*stride+i]
  }
  for(let i=0;i<stride;i+=k+2){
   const lever=[0,0,0,0]
   for(let j=0;j<k;j++)lever[indices[j]]=values[i+j]*1e-6
   arms.push(lever);capacity.push(Math.max(0,values[i+k]/10));passive.push(Math.max(0,values[i+k+1]/10))
  }
 }
 return {arms,capacity,passive,limited}
}
export function problem(chain,metrics,toe,side){
 if(metrics[side].demand){
  const {q,demand}=metrics[side]
  return {...properties(q,true),q,demand,hipExtrapolated:q[0]>120}
 }
 const {hip:H,knee:K,ankle:A}=chain.points
 const s=lateral(side),tilt=Math.atan2(K[2]-H[2],H[1]-K[1])
 const spread=Math.atan2(s*(K[0]-H[0]),Math.hypot(H[1]-K[1],K[2]-H[2]))
 const ankle=Math.atan2(s*Math.sin(toe)*(K[0]-A[0])+Math.cos(toe)*(K[2]-A[2]),K[1]-A[1])
 const q=[metrics.pitch+tilt/rad,-spread/rad,metrics[side].kneeAngle,ankle/rad]
 const {hip,knee,ankle:foot}=chain.momentsNm
 const hinge=m=>Math.cos(toe)*m[0]-s*Math.sin(toe)*m[2]
 const demand=[hip[0],s*hip[2]*Math.cos(tilt),-hinge(knee),hinge(foot)]
 return {...properties(q),q,demand}
}
export function solveLeg(input,options={},side='l'){
 const {arms,capacity,passive,demand,limited}=input
 const {power=1,region='glute',limit=100,limb='both'}=options
 const affected=limit<100&&(limb==='both'||limb===side)?groups.find(g=>g.id===region).indices:[]
 const caps=capacity.map((v,i)=>v*2.5*power*(affected.includes(i)?limit/100:1))
 // At 1x and above, size the common strength envelope to the load.
 // Uniform scaling leaves the minimum-norm force distribution unchanged.
 const result=recruitMuscles({arms,capacity:caps,passive,demand,match:canMatch(options),q:input.q,optimizer:options.optimizer})
 if(result.error)return {...result,limited,hipExtrapolated:input.hipExtrapolated}
 const sums=groups.map(g=>g.indices.reduce((sum,i)=>sum+result.y[i],0))
 const gain=Math.max(1,...result.x)
 return {...result,passive,sums,limited,hipExtrapolated:input.hipExtrapolated,gain,x:result.x.map(v=>v/gain)}
}
// A shared normalization for both legs and both poses. This changes only
// activation fractions; all active forces, relative limitations and moments stay fixed.
export function matchStrength(...legs){
 const gain=Math.max(1,...legs.map(r=>r.gain??1))
 for(const r of legs)if(r.x&&r.gain!==gain){
  r.x=r.x.map(v=>v*r.gain/gain)
  r.gain=gain
 }
 return gain
}
export function recruitLegs(frame,p,options){
 const results={}
 for(const s of ['l','r'])results[s]=solveLeg(problem(frame.simulation.chains[s],frame.metrics,frame.toe,s),options,s)
 matchStrength(results.l,results.r)
 return {...results,error:results.l.error||results.r.error,method:'opensim-rlu-4d-static'}
}
export function atGeometry(g,metrics,side,options){
 return solveLeg(problem(resolveLoads(g.loads[side]),metrics,g.toe,side),options,side)
}

export function readExtra({recruitment={}}){
 const {power=1,region='glute',limit=100,limb='both'}=recruitment
 if(!Number.isInteger(power*10)||power<.8||power>2||!groups.some(g=>g.id===region)||
    !Number.isInteger(limit)||limit<40||limit>100||!['both','l','r'].includes(limb))
   throw Error('下肢力量或发力参数无效')
 return {power,region,limit,limb,...capacityOptions(recruitment)}
}
