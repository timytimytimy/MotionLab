import {search} from '../../biomechanics/search.js'
import {barSize} from './dimensions.js'
import {defaults,createRig,ranges,rad} from './solver.js'
import {wristConfig,maxHeight,linkage} from './wrist.js'
import {armLength,joints,handForce} from './moments.js'

const steps={grip:2,touch:2,palm:5,flare:5}
export const axes=Object.fromEntries(Object.entries(steps).map(([key,step])=>{
  const [min,max]=ranges[key]
  return [key,{min,max,step,fine:1}]
}))

export function optimize({mode='fast',body}={}){
  const rig=createRig(body)
  const F=handForce(100), p=defaults(), limitDeg=7, riseLimit=.8
  const frames=Array.from({length:401},(_,i)=>rig.solve(p,i/400,true))
  const S0=frames[0].l.S
  const {a,b,calibration}=rig.arms[0], out={}
  const poses=frames.map(({k,l:{S}})=>({k,S,check:k>=1-riseLimit}))
  // Check alignment at the bottom and midrange first to avoid needless work.
  poses.sort((f,g)=>Number(g.check)-Number(f.check)||Math.min(1-f.k,Math.abs(f.k-.5))-Math.min(1-g.k,Math.abs(g.k-.5)))
  const hands=new Map(Array.from({length:ranges.palm[1]+1},(_,i)=>[i,wristConfig(calibration,i)]))
  const bottom=poses.find(f=>f.k===1)
  const windows={shoulder:[60,75],elbow:[70,90],elbowTilt:12}
  const minVertical=b*Math.cos(windows.elbowTilt*rad)
  const aligned=c=>c.tilt<=limitDeg
  const elbowOK=c=>c.inner>=windows.elbow[0] && c.inner<=windows.elbow[1]
  const objectives={
    best:c=>aligned(c)?[c.sum]:null,
    greedy:c=>aligned(c)?c.peak:null,
    reference:c=>elbowOK(c)?[c.sum]:null,
    overlap:c=>elbowOK(c)&&aligned(c)?[c.sum]:null,
  }

  // Cache the work common to adjacent grip/touch/palm combinations.
  // The cache is scoped to one run and never reused across body profiles.
  let lastGrip,lastTouch,lastPalm,shoulder,valid
  function evaluate({grip,touch,palm,flare}){
    const q=hands.get(palm)
    if(q.c<=0 || Math.abs(q.s)>barSize.shaft/2)return null
    const gx=grip/200
    if(grip!==lastGrip || touch!==lastTouch){
      lastGrip=grip
      lastTouch=touch
      lastPalm=undefined
      shoulder=0
      for(const f of poses){
        f.gz=touch/100*f.k
        f.dz=f.gz-f.S.z
        f.dx=gx-f.S.x
        shoulder=Math.max(shoulder,Math.hypot(f.dx,f.dz)*F)
      }
    }
    if(palm!==lastPalm){
      lastPalm=palm
      const top=S0.y+maxHeight(a,b,gx-q.dx-S0.x,-S0.z,q)-.001
      valid=true
      for(const f of poses){
        f.dy=top*(1-f.k)+.259*f.k-f.S.y
        if(f.dy>maxHeight(a,b,f.dx-q.dx,f.dz,q)-.0001+1e-8){valid=false;break}
      }
    }
    if(!valid)return null
    const x=Math.sin(flare*rad),z=Math.cos(flare*rad)
    linkage(out,a,b,bottom.dx-q.dx,bottom.dy,bottom.dz,x,z,q)
    const abd=Math.atan2(out.ex,out.ez)/rad
    if(!out.valid||abd<windows.shoulder[0]||abd>windows.shoulder[1])return null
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
    if(!ok)return null
    const peak=[shoulder,F*Math.sqrt(elbowSq),F*Math.sqrt(wristSq)]
    const sum=peak.reduce((a,b)=>a+b)
    const tilt=Math.acos(low/b)/rad
    return {grip,touch,palm,flare,peak,sum,tilt,abd,inner}
  }
  const result=search({axes,objectives,evaluate,seeds:3,rounds:2},{mode})
  const {grid,total,counts,coarseCount}=result
  const {best,greedy,reference}=result.winners
  if(!best || !greedy || !reference)throw Error('当前搜索没有找到全部目标的可行解，请核对约束或用 full 模式复查')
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
       if(pose.k>=1-riseLimit && pose[s].tilt>(candidate===reference?windows.elbowTilt:limitDeg)+1e-8)throw Error('Tilt')
       joints.forEach((j,k)=>peak[k]=Math.max(peak[k],F*armLength(pose[s][j],pose[s].G)))
     }
   }
   if(peak.some((v,i)=>Math.abs(v-candidate.peak[i])>1e-5))throw Error('Moment mismatch')
  }
  return {grid,total,aligned:counts.best,matched:counts.reference,overlap:counts.overlap,
    windows,best,greedy,reference,limitDeg,riseLimit,...(mode==='fast'?{mode,coarseCount}:{})}
}
