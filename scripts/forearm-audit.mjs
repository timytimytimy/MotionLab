// Same GLB, triangle refinement and frames for all three methods. This script
// is offline only. Face area ratios and normal disagreement are diagnostics,
// not physical strains or proof that a mesh is free of self-intersections.
import {refineForearms} from '../src/render/forearm.js'
import {readFileSync} from 'node:fs'
import * as T from 'three'
import {parseGLB,createSkeleton} from '../src/human/skeleton.js'
import {anatomy} from '../src/render/anatomy.js'
import {bindPose} from '../src/render/binding.js'
import bench from '../src/motions/bench/index.js'
import meta from '../assets/human-muscle-rig.json' with {type:'json'}
const raw=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url)),asset=parseGLB(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength))

function compare(mode){
  const rig=createSkeleton(asset),apply=bindPose(rig)
  const scene=new T.Scene()
  const forearmFit=mode==='C6'?undefined:(g,data)=>{refineForearms(g,data)}
  const layers=anatomy(scene,asset,rig,{forearmFit})
  const byID=new Map(meta.structures.map(s=>[s.id,{...s,P:[]}]))
  const cells=new Map([...byID.values()].map(s=>[s.cell,s]))
  for(const m of scene.children.filter(m=>m.isMesh&&!m.material.transparent&&m.geometry.attributes.palette)){
    const a=m.geometry.attributes
    for(let i=0;i<a.position.count;i++){
     const s=cells.get(Math.floor(a.palette.getX(i)*512))
     if(!s)continue
     const v=new T.Vector3().fromBufferAttribute(a.position,i)
     s.P.push({i,v,m})
    }
  }
  const landmark=p=>new T.Vector3(...meta.joints.find(j=>j.name===p.joint).position).add(new T.Vector3(...p.offset))
  const best=(arr,fn)=>arr.reduce((b,p)=>fn(p)<fn(b)?p:b)
  const nearest=(s,v)=>best(s.P,p=>p.v.distanceToSquared(v))
  const trial=bench.createModel()
  const mesh=byID.get('brachioradialis_l').P[0].m,g=mesh.geometry,attrs=g.attributes
  const {position:P,normal:N,skinIndex:B,skinWeight:W}=attrs
  const originalCount=asset.gltf.accessors[asset.gltf.meshes[0].primitives.find(p=>p.extras.layer==='muscles').attributes.POSITION].count
  const groups=['extensor_carpi_radialis_longus','extensor_carpi_radialis_brevis','extensor_digitorum','extensor_carpi_ulnaris']
  const pins=[],ids=new Set()
  for(const s of byID.values()){
   if(!groups.includes(s.base)&&s.base!=='brachioradialis')continue
   for(const {i,v} of s.P)if(v.y>.84)ids.add(i)
   if(groups.includes(s.base)){
    const at=s.attachments[0],pt=landmark(at)
    const {i,v}=nearest({...s,P:s.P.filter(v=>v.i<originalCount)},pt)
    pins.push({i,v,idx:rig.skeleton.bones.indexOf(rig.bones[at.joint])})
   }
  }
  const u=new T.Vector3(),v=new T.Vector3(),p=new T.Vector3(),n=new T.Vector3()
  const tri=(a,b,c)=>u.subVectors(b,a).cross(v.subVectors(c,a))
  const pts=[],norm=[],rest=[]
  for(const i of ids){pts[i]=new T.Vector3();norm[i]=new T.Vector3();rest[i]=new T.Vector3().fromBufferAttribute(P,i)}
  const faces=[]
  for(let j=0;j<g.index.count;j+=3){
   const a=g.index.array[j],b=g.index.array[j+1],c=g.index.array[j+2]
   if(!ids.has(a)||!ids.has(b)||!ids.has(c))continue
   const area=tri(rest[a],rest[b],rest[c]).length()
   if(area>1e-7)faces.push([a,b,c,area])
  }
  let bad=0,tiny=0,huge=0,total=0,drift=0,count=0,peak=0
  for(const preset of ['optimal','narrow','wide','open','tucked','wrist']){
    const params=bench.makePreset(preset)
    for(let step=0;step<=20;step++){
      const frame=trial.solve(params,step/20)
      apply(frame)
      layers.animate(frame)
      const bones=rig.skeleton.bones.map((bone,j)=>new T.Matrix4().multiplyMatrices(bone.matrixWorld,rig.skeleton.boneInverses[j]))
      const matrices=bones.map(m=>new T.Matrix3().setFromMatrix4(m))
      const dq=mode==='DQS'?dualTransforms(rig.skeleton):null
      for(const i of ids){
        const pos=pts[i],normal=norm[i]
        if(dq){dq(i,attrs,pos,normal);continue}
        pos.set(0,0,0);normal.set(0,0,0)
        for(let k=0;k<4;k++){
          const j=B.getComponent(i,k),w=W.getComponent(i,k)
          if(!w)continue
          pos.addScaledVector(p.fromBufferAttribute(P,i).applyMatrix4(bones[j]),w)
          normal.addScaledVector(n.fromBufferAttribute(N,i).applyMatrix3(matrices[j]),w)
        }
        normal.normalize()
      }
      for(const {i,v,idx} of pins){
        const d=pts[i].distanceTo(p.copy(v).applyMatrix4(bones[idx]))*1000
        drift+=d;peak=Math.max(peak,d);count++
      }
      for(const [a,b,c,area] of faces){
        const f=tri(pts[a],pts[b],pts[c])
        if(f.dot(n.copy(norm[a]).add(norm[b]).add(norm[c]))<0)bad++
        const ratio=f.length()/area
        if(ratio<.45)tiny++
        if(ratio>1.8)huge++
        total++
      }
    }
  }
  console.log({mode,meanMm:drift/count,peakMm:peak,count,total,normalMismatch:bad,compressed:tiny,stretched:huge})
}
for(const mode of ['LBS','DQS','C6'])compare(mode)
// Reference experiment only, based on the dual quaternion formulation of
// Kavan et al. (2008). Quaternions represent rigid transforms; align signs
// before blending. Use the identical weights and pose as the LBS control.
function dualTransforms(skeleton){
  const transforms=skeleton.bones.map((bone,j)=>{
    const m=new T.Matrix4().multiplyMatrices(bone.matrixWorld,skeleton.boneInverses[j])
    const real=new T.Quaternion().setFromRotationMatrix(m).normalize()
    const pos=new T.Vector3().setFromMatrixPosition(m).multiplyScalar(.5)
    const dual=new T.Quaternion(pos.x,pos.y,pos.z,0).multiply(real)
    return {real,dual}
  })
  const rot=new T.Quaternion(),tr=new T.Quaternion(),inverse=new T.Quaternion()
  return (i,{skinIndex,skinWeight,position,normal},p,n)=>{
    rot.set(0,0,0,0);tr.set(0,0,0,0)
    for(let k=0;k<4;k++){
      const w=skinWeight.getComponent(i,k)
      if(!w)continue
      const {real,dual}=transforms[skinIndex.getComponent(i,k)]
      const signed=rot.dot(real)<0?-w:w
      for(const key of ['x','y','z','w']){
        rot[key]+=signed*real[key]
        tr[key]+=signed*dual[key]
      }
    }
    const scale=2/rot.length()
    rot.normalize()
    tr.multiply(inverse.copy(rot).conjugate())
    p.fromBufferAttribute(position,i).applyQuaternion(rot)
    p.x+=tr.x*scale;p.y+=tr.y*scale;p.z+=tr.z*scale
    n.fromBufferAttribute(normal,i).applyQuaternion(rot)
  }
}
