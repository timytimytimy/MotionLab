import {physics} from '../../biomechanics/human/physical.js'
import {vertebralPose} from '../../biomechanics/human/vertebral.js'
import {stackAngles} from '../../biomechanics/human/stack.js'
import {bendShape} from '../../biomechanics/human/flexion.js'
import {bend} from '../../kinematics/two-link.js'
import {barSize} from '../../biomechanics/barbell.js'
import {position as V,rad,sides,lateral} from '../lower-body/support.js'

import {balance,liftoff} from './balance.js'
export const duration=4
export const lockout=.46
// Start and end the pull with zero acceleration. Use the existing
// transfer interval as the duration of each sine acceleration ramp.
// Join them with a cosine acceleration arc. Integrate twice and normalize
// by the prescribed displacement. All times are fractions of one cycle.
export function pullProgress(phase){
 if(phase<=liftoff)return 0
 if(phase>=lockout)return 1
 const length=lockout-liftoff,r=liftoff
 const x=Math.min(phase-liftoff,lockout-phase)
 const w=Math.PI/(2*r),k=Math.PI/(length-2*r)
 const ramp=y=>(y-Math.sin(w*y)/w)/w
 const arc=y=>ramp(r)+y/w+(1-Math.cos(k*y))/(k*k)
 const f=(x<r?ramp(x):arc(x-r))/(2*arc(length/2-r))
 return phase-liftoff<=length/2?f:1-f
}
// Optional hip translation. Keep the first half of the original
// cosine, including peak velocity. Brake with a trapezoidal acceleration
// bounded by its peak A, releasing the brake before liftoff. The two
// ramp lengths follow from zero final velocity and unit displacement.
export function preloadProgress(u){
 if(u<=.5)return .5-.5*Math.cos(Math.PI*u)
 if(u>=1)return 1
 const A=Math.PI**2/2,total=1-2/Math.PI
 const release=(1/8-total**2/6-1/Math.PI**2)/(1/4-total/3)
 const rise=total-release,x=u-.5
 const cube=x=>Math.max(0,x)**3
 return .5+Math.PI*x/2-A/6*((x**3-cube(x-rise))/rise-cube(u-1+release)/release)
}
const X=V(1,0,0)
const interpolate=(a,b,t)=>a+(b-a)*t
const remaining=(a,x,z=0)=>Math.sqrt(a*a-x*x-z*z)
// Minimum shaft centre z at shank fraction u, including the shaft radius.
function shankLimit(K,u){
 return K.z*u+.038+.014*Math.min(1,Math.max(0,(u-.45)/.3))
}
// Plan one spatial path per body and pose definition. f is the original
// hip excursion coordinate. No choice here changes the lift clock.
// A degree-six Bézier with the first five controls at start depth
// and the last two at terminal depth has zero slope at both endpoints.
// The nonnegative quartic basis adds clearance without moving either end.
const plans=new WeakMap()
const bendWeight=f=>16*f*f*(1-f)**2
const towardLock=f=>f**5*(6-5*f)
function plan(p,d,curve,z0){
 const entry=plans.get(d)
 const key=JSON.stringify([p,curve])
 if(entry?.key===key)return entry
 const aim=geometry(p,liftoff,d,curve).legs.l.cop.z
 // At lockout, solve the hand reach and anterior thigh boundary once.
 const path={aim,finish:aim+.042,bow:0,key}
 path.finish=geometry(p,.5,d,curve,path).bar.z
 // Each shank contact constrains the same clearance coefficient.
 // Probe independently of the requested frame grid, then recheck the
 // actual contact at every pose. Keep the original envelope for extremes.
 let bow=0
 for(let i=1;i<128;i++){
  const t=liftoff+(lockout-liftoff)*i/128
  const g=geometry(p,t,d,curve,path)
  const free=interpolate(z0,path.finish,towardLock(g.f))
  if(g.bar.z>free)bow=Math.max(bow,(g.bar.z-free)/bendWeight(g.f))
 }
 path.bow=bow>0?Math.min(bow+physics.gapM,z0):0
 plans.set(d,path)
 return path
}
// Find the additional lumbar flexion that rotates the pelvis back while the
// wrist still closes on the shaft. Both pulls use the same angular constraint.
function matchTilt(reference,target,room,solve){
 if(!(target>0&&room>0))return reference
 let lo=reference,hi=solve(room)
 const goal=reference.pitch-target
 if(hi.pitch>=goal)return hi
 for(let i=0;i<12;i++){
  const u=(lo.pitch-goal)/(lo.pitch-hi.pitch)
  const next=solve(interpolate(lo.extra,hi.extra,u))
  if(Math.abs(next.pitch-goal)<1e-11)return next
  if(next.pitch>goal)lo=next
  else hi=next
 }
 return lo
}
export function geometry(p,t,d,curve=0,path){
 const {thigh,shin,halfHip,shoulder,palm,arm}=d
 const half=p.stance/200,toe=p.toe*rad
 const phase=Math.min(t,1-t)
 const f=pullProgress(phase)
 const ankle=physics.ankle*(d.footScale??1), floor=barSize.plate/2
 // Starting knee, then the posterior solution for the hip. More abduction
 // shortens the sagittal projection of the femur at wide stances.
 // Before lift-off, solve the shoulder triangle again at each hip height.
 // Return through the ordinary descent, without repeating the setup error.
 const preload=preloadProgress(t/liftoff)
 const hipY=(p.hip+(p.preRise??0)*preload)/100
 // Choose a reachable knee pole before IK, leaving 4 degrees for lateral shifts.
 const steady=p.track==='steady'
 const kx=Math.min(half+(steady&&half>.25?0:.059*Math.sin(toe)),halfHip+thigh*Math.sin(46*rad))
 const kz=steady?p.kneeStart/1000:.087*Math.cos(toe)
 const ky=ankle+remaining(shin,kx-half,kz)
 const hz=kz-remaining(thigh,kx-halfHip,ky-hipY)
 const lock=ankle+remaining(thigh+shin,half-halfHip)-.001
 const z0=p.distance/100
 // At lift-off the bar height is fixed. Solve the projected torso/arm
 // triangle for the shoulder. The bar then follows the hanging arms.
 const base=V(0,shoulder.y,shoulder.z)
 const reach=remaining(arm*.9995,p.grip/200-palm.x-shoulder.x)
 const start=V(0,hipY,hz)
 const wrist=V(0,floor-palm.y,z0-palm.z)
 const drive=f*f
 const L=p.lumbar??0,T=p.thoracic??0
 const neutral=.12+.72*(1-f)+((L||T)&&f<1?0:curve)
 const solve=extra=>{
  const flex=(L||T||extra)&&f<1?bendShape(d.links,base,L+extra,T,f,neutral):null
  const back=flex?.back??base
  const pivot=bend(start,wrist,back.length(),reach,V(0,1.6,1)).sub(start)
  const angle=Math.atan2(pivot.z,pivot.y)-Math.atan2(back.z,back.y)
  return {extra,flex,back,pitch:interpolate(angle,2*rad,.44*f+.56*drive)}
 }
 // The same neutral curve cancels in the pitch difference. Weight the
 // correction toward the floor and release it continuously at lockout.
 const reference=solve(0)
 const pose=matchTilt(reference,(p.posteriorTilt??0)*rad*(1-f)**3,24-L,solve)
 const {flex,back}=pose
 const posteriorTilt=(reference.pitch-pose.pitch)/rad
 const pitch=p.response?.pitch??pose.pitch
 const q=stackAngles(d.links,neutral)
 const pelvis=pitch+q[0]
 const spine=vertebralPose(pelvis,(flex?.lumbar??0)*rad-q[0],(flex?.thoracic??0)*rad)
 const x=p.shift/100*(1-f)
 const rotated=back.clone().applyAxisAngle(X,pitch)
 function at(z,target){
  // Recompute attainable extension as the pelvis moves in the sagittal plane.
  const ceiling=steady?ankle+remaining(thigh+shin,half-halfHip,z)-.001:lock
  const hip=V(x,p.response?.height??interpolate(hipY,ceiling,f),z)
  const shoulders=rotated.clone().add(hip)
  const joints={}
  for(const side of sides){
   const s=lateral(side),H=hip.clone().add(V(s*halfHip,0,0))
   const A=V(s*half,ankle,0)
   const pole=V(s*kx,ky,kz)
   const K=bend(H,A,thigh,shin,pole)
   if(p.inward&&!p.response){
    const axis=A.clone().sub(H).normalize()
    const natural=K.clone().sub(H),angle=s*p.inward*rad*(1-f)**2
    const rotate=w=>K.copy(natural).applyAxisAngle(axis,angle*w).add(H)
    // A prescribed knee rotation cannot move the grounded shaft. Limit the
    // target by the same clearance envelope used for the moving bar.
    const clear=()=>shankLimit(K,(floor-A.y)/(K.y-A.y))<=z0
    rotate(1)
    if(!clear()){
     let lo=0,hi=1
     for(let i=0;i<20;i++){
      const w=(lo+hi)/2
      rotate(w)
      if(clear())lo=w
      else hi=w
     }
     rotate(lo)
    }
   }
   joints[side]={H,K,A}
  }
  // A reduced shank envelope routes the shaft past both knees. Recompute
  // height from the arm constraint as the horizontal target is corrected.
  const bar=V(hip.x,0,target)
  for(let i=0;i<5;i++){
   bar.y=shoulders.y-remaining(reach,shoulders.z-bar.z+palm.z)+palm.y
   if(!f&&p.preRise&&Math.abs(bar.y-floor)<1e-10)bar.y=floor
   if(i===4)break
   if(steady&&f===1){
    const {K}=joints.l
    const h=Math.min(1,Math.max(0,(bar.y-K.y)/(hip.y-K.y||1)))
    bar.z=Math.max(interpolate(K.z,hip.z,h)+.052+.042*h,shoulders.z+palm.z)
   }else bar.z=target
   for(const {K,A} of Object.values(joints)){
    const u=Math.min(1,(bar.y-A.y)/(K.y-A.y))
    const fade=Math.min(1,Math.max(0,(bar.y-K.y)/.18))
    const clearance=shankLimit(K,u)*(1-fade*fade*(3-2*fade))
    bar.z=Math.max(bar.z,clearance)
   }
  }
  return {...balance(hip,bar,pitch,toe,joints,phase,flex,spine,p.kg,d.profile,d.footScale),kg:p.kg??100,spine,flex,hip,bar,pitch,toe,f,posteriorTilt}
 }
 if(p.response)return at(p.response.z,z0)
 // Preserve the original path for saved poses and A/B comparison.
 if(!steady)return at(hz*(1-drive*drive)-.05*Math.sin(Math.PI*f)**2,interpolate(z0,.112,f))
 if(!f)return at(hz,z0)
 // Hold the loaded system COM at its own lift-off projection. The arm
 // triangle determines bar height. Solve the pelvis again at each point.
 const {aim,finish,bow}=path??plan(p,d,curve,z0)
 const target=interpolate(z0,finish,towardLock(f))+bow*bendWeight(f)
 let z=hz*(1-drive)+drive*(aim-.06),prev,best,err=Infinity
 for(let i=0;i<20;i++){
  const g=at(z,target),delta=aim-g.legs.l.cop.z
  if(Math.abs(delta)<err){best=g;err=Math.abs(delta)}
  if(err<1e-11)break
  const slope=prev?(prev.delta-delta)/(z-prev.z):.4
  prev={z,delta}
  const next=z+delta/(slope>.2&&slope<1.6?slope:.4)
  z=Math.max(-.45,Math.min(.045,next))
  if(z===prev.z)break
 }
 best.contact.drift=best.legs.l.cop.z-aim
 return best
}
