// Offline audit. Distances refer to the display mesh, not tissue thickness.
import {readFileSync,writeFileSync} from 'node:fs'
import {Scene,Vector3,Triangle,Box3,Ray} from 'three'
import meta from '../assets/human-muscle-rig.json' with {type:'json'}
import profiles from '../assets/tendon-profiles.json' with {type:'json'}
import {createSkeleton,parseGLB} from '../src/human/skeleton.js'
import {inspectTendons} from '../src/render/tendon-links.js'
import {anatomy} from '../src/render/anatomy.js'
import {bindPose} from '../src/render/binding.js'
import {buildTendonMask} from '../src/render/tendons.js'
import bench from '../src/motions/bench/index.js'
import elbow from '../src/motions/elbow-demo/index.js'

const raw=readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
const asset=parseGLB(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength))
const scene=new Scene(), rig=createSkeleton(asset),apply=bindPose(rig)
const layers=anatomy(scene,asset,rig)
const ids=new Map(meta.structures.map(s=>[s.id,{...s,points:[],faces:[]}]))
const cells=new Map([...ids.values()].map(s=>[s.cell,s]))
for(const patch of meta.patches)cells.set(patch.cell,ids.get(patch.covering))
const body=scene.children.find(m=>m.material?.bumpMap&&!m.material.transparent)
const mask=buildTendonMask(body.geometry,meta)
for(const m of scene.children.filter(m=>m.isMesh&&!m.material.transparent&&m.geometry.attributes.palette)){
  const {index,attributes:a}=m.geometry
  const points=Array.from({length:a.position.count},(_,i)=>{
    const s=cells.get(Math.floor(a.palette.getX(i)*512))
    const v=new Vector3().fromBufferAttribute(a.position,i)
    const p={i,m,v,s,bind:v.clone()}
    s?.points.push(p)
    return p
  })
  for(let i=0;i<index.count;i+=3){
    const [a,b,c]=[0,1,2].map(j=>points[index.getX(i+j)])
    if(a.s)a.s.faces.push({tri:new Triangle(a.v,b.v,c.v),points:[a,b,c],box:new Box3().setFromPoints([a.v,b.v,c.v])})
  }
}
const tmp=new Vector3()
const xyz=v=>v.toArray().map(x=>Math.round(x*1000)).join(' ')
const landmark=p=>new Vector3(...meta.joints.find(j=>j.name===p.joint).position).add(new Vector3(...p.offset))
const rows=[]
const used=new Set(),faces=new Set()
for(const s of ids.values()){
  if(s.layer!=='muscles')continue
  for(const key of ['start','end']){
    const [type,...targets]=profiles[s.base][key]
    const entry={s,key,type,targets,peak:0}
    rows.push(entry)
    if(!s.attachments?.length)continue
    const pathPoint=landmark(key==='start'?s.attachments[0]:s.attachments.at(-1))
    const via=key==='end'&&profiles[s.base].via
    const check=key==='end'&&profiles[s.base].contact
    const mark=check?new Vector3(...check).multiplyScalar(.001):pathPoint
    if(check&&s.side==='right')mark.x*=-1
    const target=(via?[via]:targets).map(t=>ids.get(t+s.id.slice(-2))??ids.get(t))
    const local=s.points.map(p=>({p,d:p.v.distanceTo(mark)})).sort((a,b)=>a.d-b.d)
    // The asset path may continue along a separate native tendon or fascia.
    const near=local.filter(({d})=>d<local[0].d+.012).slice(0,24).map(o=>o.p)
    const zone=target.flatMap(t=>t.faces)
    let gap=Infinity,hit
    for(const p of near)for(const f of zone){
      if(f.box.distanceToPoint(p.v)>gap)continue
      const distance=f.tri.closestPointToPoint(p.v,tmp).distanceTo(p.v)
      if(distance<gap){gap=distance;hit={p,f}}
    }
    const candidates=zone.filter(f=>f.box.distanceToPoint(hit.p.v)<gap+.018)
    for(const f of candidates){faces.add(f);for(const p of f.points)used.add(p)}
    for(const p of near)used.add(p)
    Object.assign(entry,{mark,near,candidates,hit,gap,path:Math.min(...s.points.map(p=>p.v.distanceTo(pathPoint))),coverage:Math.max(...near.map(p=>mask[p.i]))})
  }
}
const linkMesh=scene.getObjectByName('tendon-links')
const bones=[...ids.values()].filter(s=>s.layer==='bones')
for(const s of bones){
  s.bounds=new Box3()
  for(const p of s.points)used.add(p)
}
const probe=new Ray(), delta=new Vector3(),contact=new Vector3(),box=new Box3()
const checks={}
function measure(label){
  for(const s of bones)s.bounds.setFromPoints(s.points.map(p=>p.v))
  for(const p of inspectTendons(linkMesh)){
    const r=checks[p.id]??={hits:{},min:1,max:0,turn:1,gap:0}
    let prev
    for(let j=0;j<p.path.length;j++){
      const row=p.path[j],n=linkMesh.userData.ringSize
      const anchor=p.rows[j/p.steps]
      if(anchor)for(const [a,k] of [[anchor.a,n/2],[anchor.b,0]]){
        tmp.fromBufferAttribute(linkMesh.geometry.attributes.position,p.first+j*n+k)
        r.gap=Math.max(r.gap,tmp.distanceTo(a.mesh.getVertexPosition(a.index,delta)))
      }
      if(!j)continue
      const a=p.path[j-1].center,b=row.center
      delta.subVectors(b,a)
      const span=delta.length()
      r.min=Math.min(r.min,span);r.max=Math.max(r.max,span)
      delta.normalize()
      if(prev)r.turn=Math.min(r.turn,prev.dot(delta))
      prev=delta.clone()
      probe.set(a,delta)
      box.setFromPoints([a,b])
      for(const s of bones){
        if(!box.intersectsBox(s.bounds))continue
        for(const f of s.faces){
          const t=f.tri
          if(!probe.intersectTriangle(t.a,t.b,t.c,false,contact))continue
          const distance=a.distanceTo(contact)
          if(distance>=span||distance<0)continue
          // Ignore the final 4 mm of the insertion into the configured bone.
          if(s.base===p.rows.at(-1).b.id && contact.distanceTo(p.path.at(-1).center)<.004)continue
          const key=label+'-'+p.side+'-'+j+'-'+s.base
          r.hits[key]=(r.hits[key]||0)+1
          break
        }
      }
    }
  }
}

function checkPose(frame,label){
  apply(frame)
  layers.animate(frame)
  for(const p of used)p.m.getVertexPosition(p.i,p.v)
  for(const f of faces)f.box.setFromPoints([f.tri.a,f.tri.b,f.tri.c])
  measure(label)
  for(const r of rows){
    if(!r.near)continue
    let d=Infinity
    for(const f of r.candidates)for(const p of r.near){
      if(f.box.distanceToPoint(p.v)>d)continue
      d=Math.min(d,f.tri.closestPointToPoint(p.v,tmp).distanceTo(p.v))
    }
    if(d>r.peak){r.peak=d;r.pose=label}
  }
}
layers('tension',[])
let poses=0
if(!process.argv.includes('--bind')){
  for(const motion of [bench,elbow]){
    const model=motion.createModel()
    for(const name of Object.keys(motion.presets).filter(n=>n!=='custom')){
      const params=motion.makePreset(name)
      if(motion===elbow&&name==='normal')params.angle=120
      for(const time of [0,.1,.2,.25,.3,.4,.45,.5,.51,.55,.6,.7,.75,.8,.9,1]){
        checkPose(model.solve(params,time),motion.id+'-'+name+'-'+time)
        poses++
      }
    }
  }
}
const mm=d=>d==null?'':(d*1000).toFixed(2)
function assessment(r){
  if(!r.near)return 'proxy-no-path'
  if(r.key==='end'&&profiles[r.s.base].via)return 'intermediate-contact'
  if(r.type==='direct')return 'muscle-contact'
  if(r.peak>.01||r.gap>.01)return 'broad-sheet-review'
  return r.coverage<60?'weak-mask-review':'sampled'
}
const report=rows.map(r=>[r.s.id,r.key,r.type,r.targets.join('/'),mm(r.path),mm(r.gap),r.near&&poses?mm(r.peak):'',r.pose,r.coverage,
  r.hit?xyz(r.hit.p.bind):'',r.hit?r.hit.f.points[0].s.id:'',assessment(r)])
const header='mesh,end,kind,target,landmarkToVertex_mm,bindSurface_mm,peakSample_mm,pose,peakMask255,sourceXYZ_mm,nearestStructure,status'
const out=[header,...report.map(a=>a.join(','))].join('\n')+'\n'
const destination=process.argv.slice(2).find(a=>!a.startsWith('--'))
if(destination)writeFileSync(destination,out)
console.log({poses,ends:rows.length,missing:rows.filter(r=>!r.near).length})
for(const [id,r] of Object.entries(checks))console.log(id,mm(r.min),mm(r.max),r.turn.toFixed(2),mm(r.gap),r.hits)
// 0.01 mm numerical tolerance at the sampled skinned anchor vertices.
if(Object.values(checks).some(r=>Object.keys(r.hits).length||!(r.gap<.00001&&r.min>0&&r.turn>0)))
  process.exitCode=1
