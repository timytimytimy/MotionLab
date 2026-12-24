import {Quaternion,Vector3} from 'three'
import {aimPrior,checkSpan,closeChain} from '../kinematics/closure.js'
import samples from './girdle.json' with {type:'json'}

const rad=Math.PI/180
const V=(...args)=>new Vector3(...args)
const turn=(axis,angle)=>new Quaternion().setFromAxisAngle(axis,angle*rad)
const [,L,U]=samples.axes
const baselineUp=4
export function sampleGirdle(retract,lift,up) {
  const inputs=[retract,lift,up]
  const fractions=samples.axes.map((axis,i)=>{
    const v=inputs[i]
    if(!(v>=axis[0] && v<=axis.at(-1)))throw new RangeError('肩带姿态超出参考范围')
    return (v-axis[0])/(axis[1]-axis[0])
  })
  const [r,l,u]=fractions.map((p,i)=>Math.min(Math.floor(p),samples.axes[i].length-2))
  const [x,y,z]=[fractions[0]-r,fractions[1]-l,fractions[2]-u]
  const result=[0,0,0,0,0,0]
  for(let a=0;a<2;a++)for(let b=0;b<2;b++)for(let c=0;c<2;c++){
    const weight=(a?x:1-x)*(b?y:1-y)*(c?z:1-z)
    const row=samples.rows[((r+a)*L.length+l+b)*U.length+u+c]
    for(let k=0;k<6;k++)result[k]+=weight*row[k]
  }
  return result
}

// All lengths and rotations are in the thorax parent frame. A single
// anatomical landmark identifies the AC point on BOTH rigid segments.
export function createShoulder({side,bones,body}) {
  const sign=side==='l'?1:-1
  const bone=name=>bones[name+'_'+side]
  const clav=bone('clavicle'),scap=bone('scapula'),upper=bone('upper_arm')
  const parent=clav.parent
  if(parent!==scap.parent||upper.parent!==scap)throw Error('肩带骨架层级不兼容')
  const axes=body.axes[scap.name].dof
  const sc=clav.position.clone(),st=scap.position.clone(),gh=upper.position.clone()
  const ac=V(...body.landmarks.ac[side]).sub(V(...body.axes[parent.name].position))
  const clavArm=ac.clone().sub(sc),scapArm=ac.clone().sub(st)
  const edge=scapArm.clone().sub(gh)
  const first=clavArm.length(),second=edge.length()
  const rest=turn(V(...axes.upward),baselineUp)
  const scYaw=v=>Math.atan2(v.z,sign*v.x)
  const scPitch=v=>Math.atan2(v.y,Math.hypot(v.x,v.z))
  // Retain the GH centre used to generate the arm IK and force atlas at the
  // reference lift/up settings. Add OpenSim translations for other settings.
  // The scapula origin moves on closure, so always use the saved bind offset.
  function target({retract,lift,up}) {
    const [x,y,z,rx,ry,rz]=sampleGirdle(retract,lift,up)
    const baseline=turn(V(...axes.protraction),-retract).multiply(rest)
    const center=gh.clone().applyQuaternion(baseline).add(st).add(V(sign*z,y,x).multiplyScalar(body.surface.shoulderScale??1))
    checkSpan(first,second,sc.distanceTo(center))
    // Right-side OpenSim [anterior, superior, right] -> bind frame.
    // Mirror axial vectors with the determinant sign as well.
    const axis=V(-rz,-sign*ry,-sign*rx)
    const angle=axis.length()
    const prior=new Quaternion().setFromAxisAngle(axis.normalize(),angle).multiply(rest)
    return {center,prior,world:parent.localToWorld(center.clone())}
  }

  function solve({center,prior},elbow,tracking) {
    const arm=parent.worldToLocal(elbow.clone()).sub(center)
    // A weak preference for glenoid alignment, not a fixed scapulohumeral
    // ratio. Only the direction of the actual solved humerus enters here.
    const facing=V(sign,0,.4).normalize().applyQuaternion(prior)
    const guide=aimPrior(facing,arm,tracking).multiply(prior)
    const desired=edge.clone().applyQuaternion(guide)
    const {point,error}=closeChain({start:sc,end:center,first,second,
      preferred:center.clone().add(desired)})
    const along=point.clone().sub(sc)
    clav.quaternion.setFromUnitVectors(clavArm.clone().normalize(),along.clone().normalize())
    const correction=new Quaternion().setFromUnitVectors(desired.normalize(),point.clone().sub(center).normalize())
    scap.quaternion.copy(correction).multiply(guide).normalize()
    scap.position.copy(center).sub(gh.clone().applyQuaternion(scap.quaternion))

    const onScap=scapArm.clone().applyQuaternion(scap.quaternion).add(scap.position)
    const onClav=clavArm.clone().applyQuaternion(clav.quaternion).add(sc)
    return {
      ac:parent.localToWorld(point).toArray(),
      closureError:Math.max(error,onScap.distanceTo(onClav)),
      clavicleElevation:(scPitch(along)-scPitch(clavArm))/rad,
      clavicleProtraction:(scYaw(along)-scYaw(clavArm))/rad,
      priorAdjustment:prior.angleTo(scap.quaternion)/rad
    }
  }
  return {target,solve}
}
