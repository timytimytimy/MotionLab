import {Vector3} from 'three'
import {bend} from '../../kinematics/two-link.js'
import {twoSupports} from '../../simulation/contacts.js'
import {resolveLoads} from '../../simulation/kernel.js'

export const rad=Math.PI/180
export const sides=['l','r']
export const massKg=100
export const duration=4
export const position=(...args)=>new Vector3(...args)
export const lateral=s=>s==='l'?1:-1
export const fraction=t=>.5-.5*Math.cos(Math.PI*Math.min(1,t/.46,(1-t)/.46))
export const rack=bar=>bar==='high'?position(0,.521,-.107):position(0,.453,-.110)
const X=position(1,0,0)
const remaining=(a,x,z=0)=>Math.sqrt(a*a-x*x-z*z)

// Build a symmetric target first. The shin and thigh have fixed lengths.
// The femur pitch refers to the sagittal projection, measured from vertical.
export function geometry(p,t,{thigh,shin,halfHip}){
 const f=fraction(t),toe=p.toe*rad,half=p.stance/200
 const beta=p.depth*rad*f
 const sweep=Math.sin(f*Math.PI/2)
 const tilt=(4+(p.shin-4)*sweep)*rad
 const travel=shin*Math.sin(tilt)
 const kneeZ=travel*Math.cos(toe)
 const kneeX=half-(half-halfHip)*shin/(shin+thigh)*(1-sweep)+travel*Math.sin(toe)
 const ankleY=.066
 const kneeY=ankleY+remaining(shin,kneeX-half,kneeZ)
 const leg=remaining(thigh,kneeX-halfHip)
 const hip=position(p.shift*.01*f*f,kneeY+leg*Math.cos(beta),kneeZ-leg*Math.sin(beta))
 const back=rack(p.rack)
 // Keep the bar over the requested centre of pressure. Solve the torso angle,
 // never stretch the spine or insert a second translation at the shoulders.
 const z=.03+(p.balance*.01-.03)*f
 const ratio=(z-hip.z)/back.length()
 if(!Number.isFinite(ratio)||Math.abs(ratio)>1)throw RangeError('杠位不可达')
 const pitch=Math.asin(ratio)-Math.atan2(back.z,back.y)
 const bar=back.applyAxisAngle(X,pitch).add(hip)
 const span=2*(half+z*Math.tan(toe))
 const forces=twoSupports({spanM:span,centerM:bar.x,weightN:massKg*9.81})
 const legs={},loads={}
 for(const side of sides){
  const s=lateral(side)
  const H=hip.clone().add(position(s*halfHip,0,0))
  const A=position(s*half,ankleY,0)
  const K=bend(H,A,thigh,shin,position(s*kneeX,kneeY,kneeZ))
  const cop=position(s*span/2,0,z)
  const forceN=[0,-(s===1?forces.positive:forces.negative)[1],0]
  const points={hip:H.toArray(),knee:K.toArray(),ankle:A.toArray()}
  loads[side]={points,contacts:[{path:Object.keys(points),point:cop.toArray(),forceN,source:'bar-only-static-support'}]}
  const femur=H.clone().sub(K),tibia=K.clone().sub(A)
  legs[side]={H,K,A,cop,share:forceN[1]/(massKg*9.81)*100,
    kneeAngle:femur.angleTo(tibia)/rad,
    hipAngle:femur.angleTo(position(0,1,0).applyAxisAngle(X,pitch))/rad,
    shinAngle:Math.atan2(tibia.z,tibia.y)/rad}
 }
 return {legs,loads,hip,bar,pitch,toe,f}
}
export function measures(g){
 const result={pitch:g.pitch/rad,height:g.bar.y*100,left:g.legs.l.share}
 for(const s of sides){
  const leg=g.legs[s],chain=resolveLoads(g.loads[s])
  result[s]={hipAngle:leg.hipAngle,kneeAngle:leg.kneeAngle,shinAngle:leg.shinAngle}
  // Only the sagittal component, not the norm of the full 3D vector.
  for(const key of ['hip','knee','ankle'])result[s][key]=Math.abs(chain.momentsNm[key][0])
 }
 return result
}
