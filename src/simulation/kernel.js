import {inverse} from './inverse.js'
import {loadPath} from './load-path.js'
import {report} from './report.js'
// Plain SI values in one right-handed world frame. Inputs are supplied by
// motion adapters. No assumptions about joint names, laterality or equipment.
const vec3 = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite)
function checkVector(v) {
  if (!vec3(v)) throw new TypeError('需要三个有限的世界坐标分量')
}

// Sum signed moments before computing magnitudes. "path" lists exactly the
// joints affected by each load, so forces from disjoint limbs never mix.
export function resolveLoads({points, contacts}) {
  const net = new Map()
  for (const point of Object.values(points)) checkVector(point)
  for (const {point, forceN, coupleNm = [0,0,0], path} of contacts) {
    checkVector(point)
    checkVector(forceN)
    checkVector(coupleNm)
    if (!Array.isArray(path) || !path.length || new Set(path).size !== path.length)
      throw new RangeError('需要非空且无重复的关节传力路径')
    const [fx,fy,fz] = forceN
    for (const key of path) {
      if (!Object.hasOwn(points,key)) throw new RangeError('未知受力点 '+key)
      const p=points[key], x=point[0]-p[0], y=point[1]-p[1], z=point[2]-p[2]
      const m = net.get(key) ?? [0,0,0]
      m[0]+=y*fz-z*fy+coupleNm[0]
      m[1]+=z*fx-x*fz+coupleNm[1]
      m[2]+=x*fy-y*fx+coupleNm[2]
      net.set(key,m)
    }
  }
  const momentsNm=Object.fromEntries(net)
  const magnitudesNm=Object.fromEntries(Array.from(net,([k,m])=>[k,Math.hypot(...m)]))
  return {points,contacts,momentsNm,magnitudesNm}
}

// Motion-specific forward/IK solve, then generic external loads, then optional
// recruitment. A missing muscle solution is not a zero and never drops a pose.
export function createSimulation({duration, pose, loads, recruit, support}) {
  if (!(Number.isFinite(duration) && duration>0)) throw new RangeError('动作时长无效')
  function solve(parameters,t,options={}) {
    if (!Number.isFinite(t) || t<0 || t>1) throw new RangeError('动作进度无效')
    const dt=.08
    const clock=options.clock??(x=>x)
    const sample=u=>pose(parameters,clock(Math.max(0,Math.min(1,u))),options)
    const useID=options.inverse&&!options.dynamic
    const prev=useID&&sample(t-dt/duration),next=useID&&sample(t+dt/duration)
    const frame=sample(t)
    const chains=Object.fromEntries(Object.entries(loads(frame,parameters,options))
      .map(([name,spec])=>[name,resolveLoads(spec)]))
    frame.moments=Object.fromEntries(Object.entries(chains).map(([k,c])=>[k,c.magnitudesNm]))
    const state=frame.simulation={
      schema:'motionlab.simulation/1',seconds:t*duration,chains,
      method:'external-moments',recruitment:null,
    }
    if (!recruit || options.muscles===false) {
      state.recruitment={status:recruit?'skipped':'unsupported'}
    } else {
      const result=recruit(frame,parameters,options)
      state.recruitment={...result,status:result.pending?'pending':result.error?'unavailable':'ok'}
    }
    if(support)state.support=support(frame,chains,parameters,options)
    if(!options.dynamic)state.loadPath=loadPath(frame,state.support)
    if(useID)state.inverse=inverse(frame,parameters,prev,next,dt,options.motor&&options.axial!==false)
    state.report=report(state.recruitment,state.support)
    return frame
  }

  // Stream frames to avoid accumulating full skeletons for long sequences.
  function* cycle(parameters,{steps=200,...options}={}) {
    if (!Number.isSafeInteger(steps) || steps<1) throw new RangeError('采样区间数无效')
    for(let i=0;i<=steps;i++) yield solve(parameters,i/steps,options)
  }
  return {solve,cycle}
}

// Finite differences on a uniformly sampled cycle. Do not invent endpoint
// derivatives. These are trajectory diagnostics, not inputs to a static table.
export function track(frames, readPoint) {
  const samples=Array.from(frames,frame=>{
    const point=readPoint(frame)
    checkVector(point)
    return {seconds:frame.simulation.seconds,positionM:point.slice(),velocityMps:null,accelerationMps2:null}
  })
  for(let i=1;i<samples.length-1;i++){
    const a=samples[i-1], b=samples[i], c=samples[i+1]
    const dt=(c.seconds-a.seconds)/2
    if (!(dt>0) || Math.abs(b.seconds-a.seconds-dt)>dt*1e-8)
      throw new RangeError('轨迹采样时间必须等距递增')
    b.velocityMps=b.positionM.map((_,j)=>(c.positionM[j]-a.positionM[j])/(2*dt))
    b.accelerationMps2=b.positionM.map((x,j)=>(c.positionM[j]-2*x+a.positionM[j])/(dt*dt))
  }
  return samples
}

export function change(current,baseline,band=0) {
  if (!Number.isFinite(band)||band<0) throw new RangeError('变化阈值无效')
  if (![current,baseline].every(Number.isFinite)) return {delta:null,direction:null}
  const delta=current-baseline
  return {delta,direction:Math.abs(delta)<=band?0:Math.sign(delta)}
}
