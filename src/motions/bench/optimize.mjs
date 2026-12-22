import {barSize} from './dimensions.js'
// Search the full integer grid with the exact same linkage as the viewer.
// Reject at the first failed alignment sample. The shoulder-first comparison
// uses the same eligibility requirements as the main solution.
import { readFileSync, writeFileSync } from 'node:fs'
import { defaults,parseGLB,createRig,ranges,rad } from './solver.js'
import { wristConfig,maxHeight,linkage } from './wrist.js'
import { armLength,joints,handForce } from './moments.js'
const raw=readFileSync(new URL('../../../assets/human-muscle-rig.glb',import.meta.url))
const rig=createRig(parseGLB(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength)))
const grid=Object.fromEntries(['grip','touch','palm','flare'].map(k=>{
  const [lo,hi]=ranges[k]
  return [k,Array.from({length:hi-lo+1},(_,i)=>lo+i)]
}))
const F=handForce(100), p=defaults(), limitDeg=7, riseLimit=.8, eps=1e-8
const frames=Array.from({length:401},(_,i)=>rig.solve(p,i/400,true))
const S0=frames[0].l.S
const {a,b,calibration}=rig.arms[0], out={}
const poses=frames.map(({k,l:{S}})=>({k,S,check:k>=1-riseLimit}))
// Check alignment at the bottom and midrange first to avoid needless work.
poses.sort((f,g)=>Number(g.check)-Number(f.check)||Math.min(1-f.k,Math.abs(f.k-.5))-Math.min(1-g.k,Math.abs(g.k-.5)))
const hands=grid.palm.map(palm=>({palm,q:wristConfig(calibration,palm)}))
const poles=grid.flare.map(flare=>({flare,x:Math.sin(flare*rad),z:Math.cos(flare*rad)}))
const windows={shoulder:[60,75],elbow:[70,90],elbowTilt:12}
let total=0,aligned=0,matched=0,overlap=0,best=null,greedy=null,reference=null
function prefer(peak,ref){
  for(let i=0;i<3;i++)if(Math.abs(peak[i]-ref[i])>eps)return peak[i]<ref[i]
  return false
}
const minVertical=b*Math.cos(windows.elbowTilt*rad)
for(const grip of grid.grip)for(const touch of grid.touch){
  const gx=grip/200
  let shoulder=0
  for(const f of poses){
    f.gz=touch/100*f.k
    f.dz=f.gz-f.S.z
    f.dx=gx-f.S.x
    shoulder=Math.max(shoulder,Math.hypot(f.dx,f.dz)*F)
  }
  for(const {palm,q} of hands){
    total+=poles.length
    // Side projection of the forearm ray must intersect the shaft cross-section.
    if(q.c<=0 || Math.abs(q.s)>barSize.shaft/2)continue
    const top=S0.y+maxHeight(a,b,gx-q.dx-S0.x,-S0.z,q)-.001
    let valid=true
    for(const f of poses){
      f.dy=top*(1-f.k)+.259*f.k-f.S.y
      if(f.dy>maxHeight(a,b,f.dx-q.dx,f.dz,q)-.0001+1e-8){valid=false;break}
    }
    if(!valid)continue
    for(const {flare,x,z} of poles){
      // Read the actual upper arm projection and the interior elbow angle at contact.
      // The elbow pole (flare) is not the realized shoulder angle.
      const bottom=poses.find(f=>f.k===1)
      linkage(out,a,b,bottom.dx-q.dx,bottom.dy,bottom.dz,x,z,q)
      const abd=Math.atan2(out.ex,out.ez)/rad
      if(!out.valid||abd<windows.shoulder[0]||abd>windows.shoulder[1])continue
      const dot=out.ex*(out.wx-out.ex)+out.ey*(out.wy-out.ey)+out.ez*(out.wz-out.ez)
      const inner=Math.acos(Math.max(-1,Math.min(1,-dot/(a*b))))/rad
      const elbowOK=inner>=windows.elbow[0]&&inner<=windows.elbow[1]
      let low=b, elbowSq=0,wristSq=0,ok=true
      for(const f of poses){
        linkage(out,a,b,f.dx-q.dx,f.dy,f.dz,x,z,q)
        if(!out.valid){ok=false;break}
        if(f.check)low=Math.min(low,out.wy-out.ey)
        if(low<minVertical || (!elbowOK && low<b*Math.cos(limitDeg*rad))){ok=false;break}
        const ex=f.dx-out.ex,ez=f.dz-out.ez,wz=f.dz-out.wz
        elbowSq=Math.max(elbowSq,ex*ex+ez*ez)
        wristSq=Math.max(wristSq,q.dx*q.dx+wz*wz)
      }
      if(!ok)continue
      const peak=[shoulder,F*Math.sqrt(elbowSq),F*Math.sqrt(wristSq)]
      const sum=peak.reduce((a,b)=>a+b)
      const tilt=Math.acos(low/b)/rad
      const candidate={grip,touch,palm,flare,peak,sum,tilt,abd,inner}
      if(elbowOK){
        matched++
        if(!reference||sum<reference.sum)reference=candidate
      }
      if(tilt>limitDeg)continue
      if(elbowOK)overlap++
      if(!greedy||prefer(peak,greedy.peak))greedy=candidate
      aligned++
      if(!best||sum<best.sum)best=candidate
    }
  }
}
if(!best||!greedy||!reference)throw Error('No eligible pose')
// Verify both arms with the full animated skeleton, including hand orientation.
for(const candidate of [best,greedy,reference]){
 const {grip,touch,flare,palm}=candidate
 p.grip=grip;p.touch=touch
 for(const side of ['l','r'])Object.assign(p[side],{palm,flare})
 const peak=[0,0,0]
 for(let i=0;i<=400;i++){
   const pose=rig.solve(p,i/400)
   if(pose.clamp>1e-8)throw Error('Unreachable')
   for(const s of ['l','r']){
     const {W,E}=pose[s],m=rig.bones['middle_01_'+s].matrixWorld.elements
     const actual=(Math.atan2(W.z-E.z,W.y-E.y)-Math.atan2(m[14]-W.z,m[13]-W.y))/rad
     if(Math.abs(actual-palm)>1e-5)throw Error('Wrist mismatch')
     if(pose.k===1 && (Math.abs(pose[s].abduction-candidate.abd)>1e-6||Math.abs(180-pose[s].flex-candidate.inner)>1e-6))throw Error('Angles')
     if(pose.k>=1-riseLimit && pose[s].tilt>(candidate===reference?windows.elbowTilt:limitDeg)+eps)throw Error('Tilt')
     joints.forEach((j,k)=>peak[k]=Math.max(peak[k],F*armLength(pose[s][j],pose[s].G)))
   }
 }
 if(peak.some((v,i)=>Math.abs(v-candidate.peak[i])>1e-5))throw Error('Moment mismatch')
}
const record={total,aligned,matched,overlap,windows,best,greedy,reference,limitDeg,riseLimit}
console.log(record)
writeFileSync(new URL('./optimum.json',import.meta.url),JSON.stringify({grid,...record},null,2)+'\n')
