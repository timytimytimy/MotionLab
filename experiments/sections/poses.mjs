import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
const poses=[]
for(const m of [conv,sumo]){
 const model=m.createModel()
 for(const [L,T] of [[0,0],[0,18],[24,0],[24,18]]){
  const p={...m.makePreset('standard'),lumbar:L,thoracic:T}
  const g=model.geometry(p,.04),f=model.solve(p,.04),a=f.simulation.recruitment.l
  if(a.pull?.bundleForces)throw Error("Run this baseline capture in V54")
  poses.push({toe:g.toe,legs:['l','r'].map(side=>['H','K','A'].map(j=>g.legs[side][j].toArray())),id:m.id,L,T,pelvis:f.stack.pelvis,pitch:g.pitch,bar:g.bar.z-g.hip.z,
    arm:g.contact.body[2][1].z-g.hip.z,q:f.metrics.l.q,tau:f.metrics.l.demand,
    hip:f.stack.pelvis+g.legs.l.tilt,com:g.contact.body[1][1].z-g.hip.z,
    old:[a.pull.discs[1].compression,a.pull.discs[1].shear,a.pull.forces[0],a.sums[0]]})
 }
}
console.log(JSON.stringify(poses))
