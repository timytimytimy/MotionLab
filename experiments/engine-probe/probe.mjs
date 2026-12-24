// Research only. Copy into an isolated directory containing @mujoco/mujoco@4.2.0.
// Run: node probe.mjs poses.jsonl ref.jsonl
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import init from '@mujoco/mujoco'
const mj=await init()
assert.equal(mj.mj_versionString(),'4.2.0')
const read=file=>readFileSync(file,'utf8').trim().split('\n').map(x=>JSON.parse(x))
const poses=read(process.argv[2]),ref=read(process.argv[3])
assert.equal(poses.length,808)
assert.equal(ref.length,808)
const key=r=>[r.id,r.event,r.i].join('/')
const qpos=r=>r.parts.flatMap(b=>[...b.pos,b.q[3],...b.q.slice(0,3)])
const run=(xml,test)=>{
 const m=mj.MjModel.from_xml_string(xml)
 const d=new mj.MjData(m),buf=new mj.DoubleBuffer(Math.max(6,m.nv))
 try{return test(m,d,buf)}finally{buf.delete();d.delete();m.delete()}
}
const begin=performance.now()
for(let start=0;start<poses.length;start+=101){
 const reps=poses.slice(start,start+101),parts=reps[0].parts
 assert.equal(parts.length,22)
 // Compile one MJCF per repetition. No constraints, geometry or contacts.
 const bodies=parts.map(b=>'<body><freejoint/><inertial pos="0 0 0" mass="'+b.m+'" diaginertia="'+b.I.join(' ')+'"/></body>').join('')
 const xml='<mujoco><option gravity="0 -9.81 0"/><worldbody>'+bodies+'</worldbody></mujoco>'
 run(xml,(m,d,buf)=>{
  const q=reps.map(qpos),dt=.08
  let F=0,M=0
  for(const [i,r] of reps.entries()){
   assert.equal(key(r),key(ref[start+i]))
   assert.equal(r.i,i)
   assert.equal(r.duration,4)
   d.qpos.set(q[i])
   const diff=j=>{
    mj.mj_differentiatePos(m,buf,dt,q[i],q[Math.min(100,Math.max(0,j))])
    return buf.GetView().slice()
   }
   const a=diff(i-2),b=diff(i+2)
   for(let j=0;j<m.nv;j++){
    d.qvel[j]=(b[j]-a[j])/2
    d.qacc[j]=(b[j]+a[j])/dt
   }
   mj.mj_inverse(m,d)
   const X=d.xmat,tau=d.qfrc_inverse
   r.parts.forEach((p,k)=>{
    assert.equal(p.name,parts[k].name)
    assert.equal(p.m,parts[k].m)
    assert.deepEqual(p.I,parts[k].I)
    const expected=ref[start+i].w[k]
    for(let j=0;j<3;j++){
     // Translation in world coordinates, angular components in body frame.
     const t=9*(k+1)+3*j
     const moment=X[t]*tau[6*k+3]+X[t+1]*tau[6*k+4]+X[t+2]*tau[6*k+5]
     F=Math.max(F,Math.abs(expected[j+3]-tau[6*k+j]))
     M=Math.max(M,Math.abs(expected[j]-moment))
    }
   })
  }
  console.log(key(reps[0]),{maxForceErrorN:F,maxMomentErrorNm:M})
  assert.ok(F<1e-6&&M<1e-6)
 })
}
console.log('8 model builds and 808 checks (ms)',Math.round(performance.now()-begin))
// Isolated contact check. One vertical slider with a 50 mm initial gap.
// Identical solref on both geoms, no arbitrary force split.
for(const tc of [.01,.02,.04]){
 const xml=`<mujoco><option gravity="0 -9.81 0" timestep=".001"/>
  <default><geom solref="${tc} 1"/></default>
  <worldbody><geom type="plane" size="1 1 .1" quat="1 -1 0 0"/>
   <body pos="0 .15 0"><joint type="slide" axis="0 1 0"/><geom size=".1" mass="100"/></body>
  </worldbody></mujoco>`
 run(xml,(m,d,buf)=>{
  let peakN=0,endN=0,impulse=0
  for(let i=0;i<2000;i++){
   mj.mj_step(m,d)
   endN=0
   if(d.ncon){
    assert.equal(d.ncon,1)
    mj.mj_contactForce(m,d,0,buf)
    endN=buf.GetView()[0] // normal component in the contact basis
   }
   impulse+=(endN-981)*.001
   peakN=Math.max(peakN,endN)
  }
  // With contacts enabled, the balancing constraint is already accounted
  // for by mj_inverse. A second subtraction would create a spurious load.
  mj.mj_forward(m,d)
  mj.mj_inverse(m,d)
  const appliedN=d.qfrc_inverse[0],constraintN=d.qfrc_constraint[0]
  console.log({tc,peakN,endN,appliedN,constraintN,impulseErrorNs:Math.abs(impulse-100*d.qvel[0])})
  assert.ok(Math.abs(appliedN)<1e-4&&Math.abs(constraintN-981)<1e-4)
  assert.ok(Math.abs(endN-981)<1e-4&&Math.abs(impulse-100*d.qvel[0])<1e-5)
 })
}

// One hinge, moving insertion, 35 mm cylinder. Unit gear and negative
// tension command so the tendon pulls. This is not a Hill model.
run(`<mujoco><option gravity="0 0 0"/>
 <worldbody>
  <site name="origin" pos="-.15 .04 0"/>
  <geom type="cylinder" name="pulley" size=".035 .05" contype="0" conaffinity="0"/>
  <site name="via" pos="0 .1 0"/>
  <body><joint type="hinge" axis="0 0 1"/>
   <geom size=".05" mass="1" contype="0" conaffinity="0"/>
   <site name="insertion" pos=".18 0 0"/></body>
 </worldbody>
 <tendon><spatial name="path"><site site="origin"/><geom geom="pulley" sidesite="via"/><site site="insertion"/></spatial></tendon>
 <actuator><motor tendon="path" gear="1"/></actuator></mujoco>`,(m,d)=>{
 const at=q=>{
  d.qpos[0]=q
  d.ctrl[0]=-100
  mj.mj_forward(m,d)
  return d.ten_length[0]
 }
 let armError=0,momentError=0,wrap=0,straight=0
 for(let i=-100;i<=100;i++){
  const q=i/100,h=1e-6
  const derivative=(at(q+h)-at(q-h))/(2*h)
  at(q)
  const arm=-d.actuator_moment[0]
  if(d.ten_wrapnum[0]===4){
   wrap++
   assert.ok(Math.abs(arm-.035)<1e-9)
  }else if(d.ten_wrapnum[0]===2)straight++
  armError=Math.max(armError,Math.abs(arm+derivative))
  momentError=Math.max(momentError,Math.abs(d.qfrc_actuator[0]-100*arm))
 }
 console.log({wrap,straight,armError,momentError})
 assert.ok(wrap+straight===201&&wrap&&straight&&armError<1e-7&&momentError<1e-7)
})

// Coupled planar two-link arm. Independent analytic joint inverse dynamics,
// full Coriolis/centrifugal terms and gravity, no contacts or actuators.
run(`<mujoco><option gravity="0 -9.81 0"/><worldbody>
 <body><joint axis="0 0 1"/><inertial mass="2" pos=".15 0 0" diaginertia=".01 .02 .02"/>
 <body pos=".3 0 0"><joint axis="0 0 1"/><inertial mass="1" pos=".125 0 0" diaginertia=".005 .008 .008"/></body>
 </body></worldbody></mujoco>`,(m,d)=>{
 let maxTorqueError=0,maxAccelerationError=0
 for(let i=0;i<=100;i++){
  const t=i*.04,a=.8*Math.sin(t),b=.6*Math.cos(2*t),v=.8*Math.cos(t),w=-1.2*Math.sin(2*t)
  const acc=[-a,-4*b],h=.3*.125*Math.sin(b)
  const m22=.008+.125**2,m12=m22+.3*.125*Math.cos(b)
  const m11=.02+2*.15**2+.3**2+2*m12-m22
  const g2=9.81*.125*Math.cos(a+b)
  const expected=[m11*acc[0]+m12*acc[1]-h*(2*v*w+w*w)+9.81*.6*Math.cos(a)+g2,
   m12*acc[0]+m22*acc[1]+h*v*v+g2]
  d.qpos.set([a,b]);d.qvel.set([v,w]);d.qacc.set(acc)
  mj.mj_inverse(m,d)
  d.qfrc_applied.set(expected)
  for(let j=0;j<2;j++)maxTorqueError=Math.max(maxTorqueError,Math.abs(d.qfrc_inverse[j]-expected[j]))
  mj.mj_forward(m,d)
  for(let j=0;j<2;j++)maxAccelerationError=Math.max(maxAccelerationError,Math.abs(d.qacc[j]-acc[j]))
 }
 console.log({maxTorqueError,maxAccelerationError})
 assert.ok(maxTorqueError<1e-9&&maxAccelerationError<1e-9)
})
