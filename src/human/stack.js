import {Vector3} from 'three'
import {stackAngles} from '../biomechanics/human/stack.js'
const X=new Vector3(1,0,0),rad=Math.PI/180
export function spineLinks(bones,center){
 return Array.from({length:5},(_,i)=>{
  const p=bones['spine_0'+(i+1)].position
  return i?[p.y,p.z]:[p.y+bones.pelvis.position.y-center.y,p.z+bones.pelvis.position.z-center.z]
 })
}
export function alignStack(rig,center,g,pull,opts){
 const {root,bones}=rig
 const spine=Array.from({length:5},(_,i)=>bones['spine_0'+(i+1)])
 const links=spineLinks(bones,center)
 const depth=pull?1-g.f:(g.f??1)
 const amount=.12+(pull ? .72 : .48)*depth+(g.curve??0)+(opts.curve??0)+(opts.dynamic?.angles[2]??0)*4
 const q=stackAngles(links,g.flex?.neutral??amount)
 if(g.flex)for(let i=0;i<6;i++)q[i]=(q[i]??0)+g.flex.add[i]
 const chest=g.pitch+(q[5]??0)
 root.quaternion.setFromAxisAngle(X,g.pitch+q[0])
 root.position.copy(g.hip).sub(center.clone().applyQuaternion(root.quaternion))
 spine.forEach((v,i)=>v.quaternion.setFromAxisAngle(X,(q[i+1]??0)-q[i]))
 // A hard stop here changes head velocity instantaneously, so inverse
 // dynamics sees a fictitious impulse all the way down to the feet.
 // Use a bounded gaze command with the original gain at neutral.
 const limit=14*rad
 const neck=-limit*Math.tanh(.25*chest/limit)+(opts.chin??0)*rad
 bones.neck_01.quaternion.setFromAxisAngle(X,neck*.55)
 bones.neck_02.quaternion.setFromAxisAngle(X,neck*.45)
 return {offsets:q,pelvis:g.pitch+q[0],chest,head:chest+neck}
}
