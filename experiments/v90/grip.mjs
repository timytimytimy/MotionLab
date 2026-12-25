// Mausehund et al., table 2. AB angle at lockout, mean 6RM load,
// observed outward/vertical ratio, mean and peak external shoulder moments.
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import bench from '../../src/motions/bench/index.js'
import {sub,unit,norm,cross,dot} from '../../packages/engine/motor.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const profile={height:1.71,kg:79.9}
const mean=a=>a.reduce((x,y)=>x+y)/a.length
// The paper excluded the shoulder rotation component. Project the moment
// from the two measured force directions on the normal to the arm plane.
function planar(f,metric="moment"){
 return mean(['l','r'].map(s=>{
  const [sh,el,wr]=['upper_arm','forearm','hand'].map(k=>f.joints[k+'_'+s].world)
  const n=unit(cross(sub(el,sh),sub(wr,el)))
  const hand=f.simulation.inverse.grip.contacts.find(c=>c.id==='hand-'+s)
  const [lateral,vertical]=hand.forceN
  const F=[lateral,vertical,0]
  const M=Math.abs(dot(n,cross(sub(hand.point,sh),F)))
  const magnitude=norm(sub(F,n.map(v=>v*dot(F,n))))
  return metric==='arm'?M/magnitude:metric==='force'?magnitude:M
 }))
}
// Figure 4: approximate group values read at the turnaround only.
// Compare with dynamic predictions after the solve. No force observation
// enters the unassisted model or the grip width selection.
for(const [target,kg,ratio,avg,peak,out,sd,bottomRatio,bottomN] of [
 [85,75.8,.01,52.5,94.7,false,.05,-.01,480],
 [85,76.9,-.03,57,99,true,.06,-.09,510],
 [75,84.0,.17,66.6,123,false,.06,.11,550],
 [65,84.8,.38,69.6,135.2,false,.07,.29,550]
]){
 const p=bench.makePreset(target===85?'tucked':bench.initial)
 if(out)p.l.flare=p.r.flare=45
 let best=Infinity,angle,grip
 for(let g=46;g<=84;g++){
  const t=recordTrial(bench,{...p,grip:g},profile,kg,9)
  const f=[...analyzeTrial(bench,t,{level:1})][0]
  const u=unit(sub(f.handPoints.l,f.joints.upper_arm_l.world))
  const a=Math.acos(u[0])*180/Math.PI
  if(Math.abs(a-target)<best){best=Math.abs(a-target);angle=a;grip=g}
 }
 const trial=recordTrial(bench,{...p,grip},profile,kg,61)
 const rows=[...analyzeTrial(bench,trial)]
 const axial=rows.map(f=>f.simulation.inverse.grip.internal.ratio)
 const moments=rows.map(f=>planar(f))
 const arms=rows.map(f=>planar(f,'arm')),forces=rows.map(f=>planar(f,'force'))
 const measured=structuredClone(trial)
 // Independent input path. This imposes a published group mean for a
 // sensitivity run. Do not count this as an independent prediction.
 measured.frames.forEach((v,i)=>v.bar.axialN=ratio*rows[i].simulation.inverse.grip.internal.verticalN)
 const replay=[...analyzeTrial(bench,measured)]
 const err=Math.max(...replay.map((f,i)=>Math.abs(f.simulation.inverse.grip.internal.axialN-measured.frames[i].bar.axialN)))
 if(err>1e-5||[...rows,...replay].some(f=>f.error||!f.simulation.inverse.grip.residual.balanced))throw Error('grasp')
 const bottom=rows.reduce((i,f,j)=>f.equipment.bar.position[1]<rows[i].equipment.bar.position[1]?j:i,0)
 console.log({bottom,predictedBottomRatio:axial[bottom],bottomRatio,bottomN,bottomArm:arms[bottom],
  bottomForce:forces[bottom],bottomNm:moments[bottom],forceOnlyNm:arms[bottom]*bottomN,
  ratioErrorSD:(mean(axial)-ratio)/sd,peakArm:Math.max(...arms),meanArm:mean(arms),peakForce:Math.max(...forces),meanForce:mean(forces),target,angle,grip,kg,ratio,predicted:mean(axial),avg,peak,meanNm:mean(moments),peakNm:Math.max(...moments),
  imposedMeanNm:mean(replay.map(f=>planar(f))),net3d:mean(rows.map(f=>norm(f.simulation.inverse.rows.upper_arm_l.momentNm))),err})
}
