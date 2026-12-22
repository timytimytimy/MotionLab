import {captureFrame} from '../../core/frame.js'
import {createRig,rad,sides} from './solver.js'
import {barSize} from './dimensions.js'
import {moments,readMass} from './moments.js'
import {muscleHighlights} from './muscles.js'

// Do not expose mutable solver vectors, even on the fast trajectory path.
function snapshot(pose) {
  for (const side of sides) {
    const arm = pose[side]
    for (const key of ['S','E','W','G','M']) {
      if (arm[key]) {
        const {x,y,z}=arm[key]
        arm[key]={x,y,z}
      }
    }
  }
  return pose
}

export function createModel(body) {
  const rig=createRig(body)
  const {phase,h}=rig.arms[0].calibration
  const geometry=(p,t)=>snapshot(rig.solve(p,t,true))
  function solve(p,t,options={}) {
    if(options===true) return geometry(p,t)
    const massKg=readMass(options.massKg)
    const pose=snapshot(rig.solve(p,t))
    const frame=Object.assign(captureFrame(rig,'bench',t),pose)
    frame.indexSpan=Math.abs(frame.joints.index_02_l.world[0]-frame.joints.index_02_r.world[0])
    frame.equipment.bar={position:[0,pose.y,pose.z],rotation:[0,0,0,1],
      massKg,dimensions:{...barSize},bottomY:.259+p.stop*.01}
    for(const side of sides){
      frame.moments[side]=moments(pose[side],massKg)
      frame.highlights[side]=muscleHighlights(pose[side],pose.k,t)
    }
    return frame
  }
  return {
    solve,geometry,dimensions:{...rig.body.dimensions},
    gripAligned:angle=>Math.abs(h*Math.sin(phase-angle*rad))<=barSize.shaft/2,
    elbowPath:p=>Array.from({length:101},(_,i)=>{
      const {l,r}=geometry(p,i/100)
      return [l.E,r.E]
    }),
  }
}
