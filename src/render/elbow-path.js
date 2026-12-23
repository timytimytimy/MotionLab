import {MathUtils,Matrix3,Matrix4,Quaternion,Vector3} from 'three'

// Visual fit to the human-muscle-rig bind pose, in metres. These coefficients
// describe shape only. They are never used to compute force or moment arms.
const profiles=new Map([
  // structure, [curvature, blend]
  ['brachioradialis',[.59,.94]],
  ['extensor_carpi_radialis_longus',[.45,.80]],
  ['extensor_carpi_radialis_brevis',[.35,.70]],
  ['extensor_digitorum',[.35,.70]],
  ['extensor_carpi_ulnaris',[.35,.70]]
])
const {smoothstep:ramp}=MathUtils
const distal=.108
const vec=()=>new Vector3()

// A guide joins the authored humeral origin to a section of the skinned
// forearm. Preserve each vertex's transverse offset from that guide.
export function elbowPaths(g,labels,origins,rig){
  const {position,palette,skinIndex,skinWeight}=g.attributes
  const paths=new Map(),matrices=new Map()
  for(const {side} of origins.values())matrices.set(side.ids[0],new Matrix4())
  const ranges=[]
  for(const [cell,m] of labels){
    if(!profiles.has(m.base))continue
    const {p,side}=origins.get(cell)
    const axis=side.axis.clone().normalize()
    const [curve,mix]=profiles.get(m.base)
    paths.set(cell,{axis,side,top:p.clone().add(side.elbow),start:p.dot(axis),
      upper:rig.skeleton.bones[side.ids[0]],fore:rig.skeleton.bones[side.ids[2]],
      curve,mix,section:[],points:[],rest:vec()})
  }
  for(let i=0;i<position.count;i++){
    const path=paths.get(Math.floor(palette.getX(i)*512))
    if(!path)continue
    const {side,axis,start,top}=path
    const rest=vec().fromBufferAttribute(position,i)
    const d=vec().subVectors(rest,side.elbow).dot(axis)
    const proximal=d>start+.004&&d<.102&&rest.distanceTo(top)>.006
    const section=Math.abs(d-distal)<.012
    if(!proximal&&!section)continue
    const weights=[]
    for(let k=0;k<4;k++){
      const w=skinWeight.getComponent(i,k)
      if(!w)continue
      const joint=skinIndex.getComponent(i,k)
      if(!matrices.has(joint))matrices.set(joint,new Matrix4())
      weights.push({mat:matrices.get(joint).elements,w})
    }
    if(section){
      path.section.push({weights,rest})
      path.rest.add(rest)
    }
    if(!proximal)continue
    const t=(d-start)/(distal-start)
    const blend=path.mix*ramp(d,start+.004,start+.019)*(1-ramp(d,.021,.102))
    path.points.push({i,t,blend,rest,weights,offset:rest.clone().sub(top)})
    const last=ranges.at(-1)
    if(last&&i-last.end<16)last.end=i+1
    else ranges.push({start:i,end:i+1})
  }
  const active=[]
  for(const path of paths.values()){
    if(!path.section.length||!path.points.length)continue
    path.rest.divideScalar(path.section.length).sub(path.top)
    for(const p of path.points)p.offset.addScaledVector(path.rest,-p.t)
    active.push(path)
  }
  const skin=new Matrix4(),inverse=new Matrix3(),value=vec()
  function linear({rest,weights}){
    const arr=skin.elements
    arr.fill(0)
    for(const {mat,w} of weights)for(let j=0;j<16;j++)arr[j]+=mat[j]*w
    return value.copy(rest).applyMatrix4(skin)
  }
  const base=vec(),span=vec(),control=vec(),goal=vec()
  const upperQ=new Quaternion(),turn=new Quaternion()
  return ()=>{
    if(!active.length)return
    for(const [i,mat] of matrices)mat.multiplyMatrices(rig.skeleton.bones[i].matrixWorld,rig.skeleton.boneInverses[i])
    for(const path of active){
      const {upper,fore,axis,rest,curve,section}=path
      const bend=fore.quaternion
      upper.getWorldQuaternion(upperQ)
      base.copy(path.top).applyMatrix4(matrices.get(path.side.ids[0]))
      span.set(0,0,0)
      for(const p of section)span.add(linear(p))
      span.divideScalar(section.length).sub(base)
      control.copy(axis).applyQuaternion(bend).sub(axis).applyQuaternion(upperQ).multiplyScalar(-curve*rest.length())
      const size=1+.47*(1-ramp(Math.abs(bend.w),.42,1))
      for(const p of path.points){
        const {i,t,rest,offset,blend}=p
        const posed=linear(p)
        turn.identity().slerp(bend,t).premultiply(upperQ)
        goal.copy(offset).applyQuaternion(turn).multiplyScalar(size)
          .add(base).addScaledVector(span,t).addScaledVector(control,t*(1-t))
        // Return just the correction to bind space. The two renderers, depth
        // pass and tendon anchors continue to use their ordinary skinning.
        inverse.setFromMatrix4(skin)
        if(Math.abs(inverse.determinant())<.05)goal.copy(rest)
        else goal.sub(posed).multiplyScalar(blend).applyMatrix3(inverse.invert()).add(rest)
        position.setXYZ(i,goal.x,goal.y,goal.z)
      }
    }
    position.clearUpdateRanges()
    for(const {start,end} of ranges)position.addUpdateRange(3*start,3*(end-start))
    position.needsUpdate=true
  }
}
