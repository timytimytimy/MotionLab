// Run against the V89 checkout. Reconstruct the instantaneous arm maps
// without solving for any new muscle or hand forces.
import {readFileSync} from 'node:fs'
import {createReadStream} from 'node:fs'
import {createInterface} from 'node:readline'
import {resolve} from 'node:path'
const [root,folder]=process.argv.slice(2)
const use=p=>import(resolve(root,p))
const {recordTrial,analyzeTrial}=await use('src/simulation/trial.js')
const {compileTrial}=await use('src/simulation/contract.js')
const {prepareLimb}=await use('src/biomechanics/human/motor-limbs.js')
const {loadAxes}=await use('src/biomechanics/human/load-axes.js')
const {socket}=await use('src/biomechanics/human/socket.js')
const ids=JSON.parse(readFileSync(folder+'/ids','utf8').split('\n')[0])
const profiles={base:{},long:{height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03},
 stress:{height:1.68,kg:80,thigh:1.1,shin:.95,torso:.93,upper:.94,lower:.93,hip:1.08,shoulder:1.05}}
let iter,opt
for await(const line of createInterface({input:createReadStream(folder+'/all')})){
 const x=JSON.parse(line)
 if(!x.sockets)continue
 if(!x.i){
  const m=(await use('src/motions/'+x.id+'/index.js')).default,t=recordTrial(m,m.makePreset(x.name),profiles[x.key],100,61)
  iter=analyzeTrial(m,t,{level:1})[Symbol.iterator]()
  const {policy,task}=compileTrial(m,t)
  opt={...policy,task}
 }
 const f=iter.next().value
 if(f.index!==x.i)throw Error('pose')
 if(!process.env.ALL&&Math.max(...x.sockets)<=.01)continue
 f.simulation.inverse={rows:x.net}
 const arms=['l','r'].map((s,i)=>{
  const {blocks:[,b]}=prepareLimb(f,s,opt)
  const {S,E,hum,fore,elbowNm}=loadAxes(f,s,opt.task.supine)
  const h=[1,2,0].map((k,j)=>hum[k]*fore[(j+2)%3]-hum[(j+2)%3]*fore[k]),l=Math.hypot(...h)
  const elbow=l>.025?h.map(t=>t/l):[(s==='l'?1:-1)*(opt.task.supine?1:-1),0,0]
  const hand=x.grips.find(v=>v.id==='hand-'+s)
  const g=socket(f.joints,s,1),axis=[g.axis[0],g.apAxis[0]/g.slopes[0],g.up[0]/g.slopes[1]]
  const joint=id=>f.joints[id+(id.startsWith('spine')?'':'_'+s)]
  const joints=['spine_05','scapula','clavicle','upper_arm','forearm','hand'].map(id=>[joint(id).world,joint(id).orientation])
  return {joints,hum,fore,sc:f.personal.scale,axis,H:[g.axis,g.apAxis.map(x=>x/g.slopes[0]),g.up.map(x=>x/g.slopes[1])],scale:f.personal.scale.shoulder,half:.04*f.personal.scale.h,budget:f.personal.profile.gripN,S,E,elbow,net:x.net["upper_arm_"+s].forceN,hand,cap:b.caps,M:b.target,A:b.arms,c:b.contact,y:b.ids.map(k=>x.forces[ids.indexOf(k)]),gap:x.sockets[i]}
 })
 console.log(JSON.stringify({key:[x.id,x.key,x.name,x.i],arms,bearing:x.bearing}))
}
