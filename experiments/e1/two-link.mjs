// Execute from an isolated directory containing only the packed engine.
// Optional --mujoco compares the same trajectory with the E0 reference.
import {compile,createSession} from '@motionlab/engine'
import {inertialLoads} from '@motionlab/engine/light'
import assert from 'node:assert/strict'

const body={schema:'motionlab.body/1',id:'two-link/1',length:.3,
 links:[{name:'a',m:2,I:[.01,.02,.02],offset:.15},{name:'b',m:1,I:[.005,.008,.008],offset:.125}]}
const h=.0002
const task={schema:'motionlab.task/1',id:'oscillate/1',bindBody({links,length}){
 function at(t){
  const a=.8*Math.sin(t),b=.6*Math.cos(2*t)
  const pivot=[length*Math.cos(a),length*Math.sin(a),0]
  const points={a:[0,0,0],b:pivot}
  const parts=links.map(({name,m,I,offset},i)=>{
   const r=i?a+b:a,origin=points[name]
   return {name,m,I,pos:[origin[0]+offset*Math.cos(r),origin[1]+offset*Math.sin(r),0],
    q:[0,0,Math.sin(r/2),Math.cos(r/2)]}
  })
  return {points,parts,a,b}
 }
 return {duration:4,pose(_,u){return {...at(u*4),t:u*4}},
  loads({t,points,parts}){
   const rows=inertialLoads(at(t-h).parts,parts,at(t+h).parts,h)
   return {required:{points,contacts:rows.map((r,i)=>({...r,path:links.slice(0,i+1).map(x=>x.name)}))}}
  }}
}}
const session=createSession(compile(body,task))
let mj,m,d
if(process.argv.includes('--mujoco')){
 mj=await (await import('@mujoco/mujoco')).default()
 m=mj.MjModel.from_xml_string(`<mujoco><option gravity="0 -9.81 0"/><worldbody>
  <body><joint axis="0 0 1"/><inertial mass="2" pos=".15 0 0" diaginertia=".01 .02 .02"/>
  <body pos=".3 0 0"><joint axis="0 0 1"/><inertial mass="1" pos=".125 0 0" diaginertia=".005 .008 .008"/></body>
  </body></worldbody></mujoco>`)
 d=new mj.MjData(m)
}
let frames=0,maxNm=0,maxRadS2=0
for(const {a,b,t,simulation} of session.cycle({},{steps:100})){
 const r=simulation.chains.required.momentsNm
 const tau=[r.a[2],r.b[2]]
 const v=.8*Math.cos(t),w=-1.2*Math.sin(2*t),acc=[-a,-4*b]
 const z=.3*.125*Math.sin(b),m22=.008+.125**2,m12=m22+.3*.125*Math.cos(b)
 const m11=.02+2*.15**2+.3**2+2*m12-m22,g2=9.81*.125*Math.cos(a+b)
 const ref=[m11*acc[0]+m12*acc[1]-z*(2*v*w+w*w)+9.81*.6*Math.cos(a)+g2,
  m12*acc[0]+m22*acc[1]+z*v*v+g2]
 if(mj){
  d.qpos.set([a,b]);d.qvel.set([v,w]);d.qacc.set(acc)
  mj.mj_inverse(m,d)
  for(let j=0;j<2;j++)maxNm=Math.max(maxNm,Math.abs(tau[j]-d.qfrc_inverse[j]))
  d.qfrc_applied.set(tau)
  mj.mj_forward(m,d)
  for(let j=0;j<2;j++)maxRadS2=Math.max(maxRadS2,Math.abs(acc[j]-d.qacc[j]))
 }
 for(let j=0;j<2;j++)maxNm=Math.max(maxNm,Math.abs(tau[j]-ref[j]))
 frames++
}
session.dispose()
d?.delete()
m?.delete()
console.log({frames,maxNm,maxRadS2:mj?maxRadS2:null})
assert.equal(frames,101)
assert.ok(maxNm<1e-6&&maxRadS2<1e-5)
