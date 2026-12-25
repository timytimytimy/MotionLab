import {add,mul,cross,unit,dot,norm} from '../../../packages/engine/motor.js'
import {Quaternion,Vector3} from 'three'
import {bodyProfile} from '../../human/body.js'

const bind=bodyProfile().axes
// TSM humeral coordinates: map the oblique elbow station and hinge to
// the measured long-axis frame, without discarding axial rotation.
const y=unit([-.00741394545,.24622301326,.01267257156])
const x=unit(cross(y,[.04940001,.03660001,.99810825]))
const z=cross(x,y)
export function humeralStation(point,hum,anterior,lateral){
 return add(add(mul(anterior,dot(point,x)),hum,-dot(point,y)),lateral,dot(point,z))
}
export function armFrame(joints,s,hum){
 const q=new Quaternion(...joints['upper_arm_'+s].orientation)
 const hinge=new Vector3(...bind['forearm_'+s].dof.flexion).applyQuaternion(q).toArray()
 const anterior=unit(cross(hinge,hum))
 if(norm(anterior)<.99)throw Error('肱骨扭转方向不确定')
 const lateral=mul(cross(anterior,hum),s==='l'?1:-1)
 const scap=new Quaternion(...joints['scapula_'+s].orientation)
 const relative=scap.invert().multiply(q).normalize().toArray()
 return {anterior,lateral,relative}
}
// Motion of the centre relative to the glenoid. Opposite the restoring
// shear, evaluated at the dynamic muscle solution. Never move a tracked joint.
export function centreState(g,frame,head,offset){
 const dir=unit(add(mul(g.apAxis,g.ap),g.up,g.superior))
 const shiftMM=mul(dir,-g.translationMM)
 const projected=add(head,shiftMM,.001)
 const localMM=g.deficitN>.01?null:[dot(shiftMM,g.apAxis),dot(shiftMM,g.up)]
 return {relative:frame.relative,shiftMM,localMM,offset,projected,limited:g.deficitN>.01}
}

// Explicit update in the scapular frame. A rotating torso must carry the
// offset with it. An unsupported reaction cannot seed the next translation.
export function centreOffset(g,local){
 return local?mul(add(mul(g.apAxis,local[0]),g.up,local[1]),.001):[0,0,0]
}
