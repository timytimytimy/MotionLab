import {benchSupport} from './support.js'
import {captureFrame} from '../../core/frame.js'
import {createRig,rad,sides} from './solver.js'
import {barSize} from './dimensions.js'
import {createSimulation} from '../../simulation/kernel.js'
import {armLoads,readMass} from './moments.js'
import {bundleNames,sample,supportsTension} from './tension.js'
import {defaultStrength} from './capacity.js'

import {muscleHighlights} from './muscles.js'

import {asym,changed} from './effort.js'
export const duration=4
function recruit(frame,p,{heatLevel=2,heatShift=-5,strength,side='r'},reader=sample) {
  if(!supportsTension(frame.bodyId))return {error:'此人体未采样'}
  const kg=frame.equipment.bar.massKg
  if(reader===sample&&changed(p.effort))return {error:'发力实验需要本机求解器'}
  const read=(role,s)=>reader(p,frame,kg,heatLevel,heatShift,strength??(kg===100?defaultStrength:1),role,s)
  const primary=read('current',side)
  const otherHeat=asym(p.effort)?read('opposite',side==='l'?'r':'l'):null
  const result={...primary,selectedSide:side,otherHeat,scope:otherHeat?'per-side':'symmetric-per-side'}
  if(result.error)return result
  const values=Array.from(result.values)
  return {...result,values,source:result.source??'opensim-rmr-atlas',
    activeN:Object.fromEntries(bundleNames.map((name,i)=>[name,values[i]]))}
}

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

export function createModel(body,source) {
  const rig=createRig(body)
  const {phase,h}=rig.arms[0].calibration
  const geometry=(p,t)=>snapshot(rig.solve(p,t,true))
  function poseFrame(p,t,options) {
    const massKg=readMass(options.kg??options.massKg)
    const pose=snapshot(rig.solve(p,t))
    const frame=Object.assign(captureFrame(rig,'bench',t),pose)
    frame.indexSpan=Math.abs(frame.joints.index_02_l.world[0]-frame.joints.index_02_r.world[0])
    frame.equipment.bar={position:[0,pose.y,pose.z],rotation:[0,0,0,1],
      massKg,dimensions:{...barSize},bottomY:.259+p.stop*.01}
    if(p.offsetM!=null)frame.equipment.bar.centerOfMass=[p.offsetM,pose.y,pose.z]
    if(p.response){
      const a=p.response.roll,bar=frame.equipment.bar
      bar.rotation=[0,0,Math.sin(a/2),Math.cos(a/2)]
      if(bar.centerOfMass){
        const x=bar.centerOfMass[0]
        bar.centerOfMass=[x*Math.cos(a),pose.y+x*Math.sin(a),pose.z]
      }
    }
    for(const side of sides){
      frame.highlights[side]=muscleHighlights(pose[side],pose.k,t)
    }
    return frame
  }
  const engine=createSimulation({body:rig.body,id:'bench',
    duration,support:benchSupport,pose:poseFrame,recruit:(frame,p,opts)=>recruit(frame,p,opts,source?.read),
    loads:(frame,p)=>Object.fromEntries(sides.map(s=>[s,armLoads(frame[s],frame.equipment.bar.massKg,p,s)]))
  })
  return {
    source,
    solve:(p,t,options)=>options===true?geometry(p,t):engine.solve(p,t,options),
    cycle:engine.cycle,geometry,dimensions:{...rig.body.dimensions},
    gripAligned:angle=>Math.abs(h*Math.sin(phase-angle*rad))<=barSize.shaft/2,
    elbowPath:p=>Array.from({length:101},(_,i)=>{
      const {l,r}=geometry(p,i/100)
      return [l.E,r.E]
    }),
  }
}
