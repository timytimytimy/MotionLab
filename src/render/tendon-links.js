import * as T from 'three'
import links from '../../assets/tendon-links.json' with {type:'json'}

// Each rail point inherits the full skin of a vertex on the named structure.
// We deform the rails before lofting: during large rotations, averaging bone
// weights across the whole joint would detach the tendon from its anchors.
const N=12, steps=5, scale=.001
const vec=()=>new T.Vector3()
function anchors(meshes,meta){
  const wanted=new Set(links.flatMap(l=>l.rows.flatMap(r=>[r[0],r[4]])))
  const ids=new Map(meta.structures.filter(s=>wanted.has(s.base)).map(s=>[s.id,{indices:[],mesh:meshes[s.layer]}]))
  const byCell=new Map(meta.structures.map(s=>[s.cell,ids.get(s.id)]))
  for(const mesh of new Set([...ids.values()].map(v=>v.mesh))){
    const uv=mesh.geometry.attributes.palette
    for(let i=0;i<uv.count;i++)byCell.get(Math.floor(uv.getX(i)*512))?.indices.push(i)
  }
  return (side,id,x,y,z)=>{
    const {mesh,indices}=ids.get(id+'_'+side)??ids.get(id)
    const goal=new T.Vector3(side==='l'?x:-x,y,z).multiplyScalar(scale)
    const v=vec()
    let gap=Infinity,index
    for(const i of indices){
      const d=v.fromBufferAttribute(mesh.geometry.attributes.position,i).distanceTo(goal)
      if(d<gap){gap=d;index=i}
    }
    if(!Number.isFinite(gap))throw Error('Missing tendon anchor: '+id)
    return {mesh,index,id,gap,v:vec()}
  }
}
const sections=new WeakMap()
export const inspectTendons=mesh=>sections.get(mesh)
export function createTendonLinks(scene,meshes,meta){
  const snap=anchors(meshes,meta)
  const parts=[],indices=[],uv=[],colors=[]
  for(const link of links)for(const side of ['l','r']){
    const first=uv.length/2,start=indices.length
    const rows=link.rows.map(r=>{
      const a=snap(side,...r.slice(0,4)),b=snap(side,...r.slice(4))
      return {a,b,center:vec(),axis:vec()}
    })
    const count=(rows.length-1)*steps+1
    const path=Array.from({length:count},(_,j)=>{
      const base=first+j*N
      for(let k=0;k<N;k++){
        const angle=2*Math.PI*k/N,u=.5+.5*Math.cos(angle)
        uv.push(u*.23,j*.095/steps)
        const tint=(.88+.045*Math.sin(k*7))*(link.taper?Math.min(1,.65+j*.065):1)
        colors.push(tint*1.09,tint,tint*.94)
        if(!j)continue
        const l=base+k,h=base+(k+1)%N
        indices.push(l-N,h-N,l,l,h-N,h)
      }
      if(j===0||j===count-1){
        for(let k=1;k<N-1;k++){
          if(j===0)indices.push(base,base+k+1,base+k)
          else indices.push(base,base+k,base+k+1)
        }
      }
      return {center:vec(),axis:vec(),normal:vec()}
    })
    parts.push({...link,side,rows,path,steps,first,start,end:indices.length})
  }
  const geometry=new T.BufferGeometry()
  const position=new T.BufferAttribute(new Float32Array(colors.length),3).setUsage(T.DynamicDrawUsage)
  geometry.setAttribute('position',position)
  geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3))
  geometry.setAttribute('uv',new T.Float32BufferAttribute(uv,2))
  geometry.setIndex(indices)
  const material=meshes.muscles.material.clone()
  material.roughness=.65
  material.bumpScale=.00013
  material.userData.tendon=true
  const mesh=new T.Mesh(geometry,material)
  mesh.name='tendon-links'
  mesh.visible=false
  mesh.frustumCulled=false
  scene.add(mesh)
  const direction=vec(),point=vec(),chord=vec(),bend=vec(),offset=vec()
  function update(){
    if(!mesh.visible)return
    for(const p of parts){
      if(!p.visible)continue
      const {rows,depth,first}=p
      for(const r of rows){
        for(const a of [r.a,r.b])a.mesh.getVertexPosition(a.index,a.v)
        r.center.lerpVectors(r.a.v,r.b.v,.5)
        r.axis.subVectors(r.b.v,r.a.v).multiplyScalar(.5)
      }
      // Smooth along both rails through the skinned controls. For the elbow
      // keep an outward arc around the olecranon as the forearm flexes.
      const path=p.path
      for(let j=0;j<rows.length-1;j++){
        const a=rows[Math.max(j-1,0)],b=rows[j],c=rows[j+1],d=rows[Math.min(j+2,rows.length-1)]
        bend.set(0,0,0)
        if(p.wrap&&j===rows.length-2){
          chord.subVectors(c.center,b.center)
          bend.subVectors(b.center,a.center).normalize()
          bend.addScaledVector(chord,-bend.dot(chord)/Math.max(1e-10,chord.lengthSq()))
          bend.multiplyScalar(p.wrap*chord.length())
        }
        for(let k=0;k<=steps;k++){
          const out=path[j*steps+k],t=k/steps,s=t*(1-t)
          out.center.lerpVectors(b.center,c.center,t)
            .addScaledVector(bend,4*s)
            .addScaledVector(offset.subVectors(b.center,a.center),s*(1-t)*.25)
            .addScaledVector(offset.subVectors(c.center,d.center),s*t*.25)
          out.axis.lerpVectors(b.axis,c.axis,t)
        }
      }
      for(let j=0;j<path.length;j++){
        const r=path[j]
        direction.subVectors(path[Math.min(j+1,path.length-1)].center,path[Math.max(0,j-1)].center)
        const endScale=p.taper?Math.min(1,.05+j*.32,.25+(path.length-1-j)*.31):1
        r.normal.crossVectors(direction,r.axis).normalize().multiplyScalar(depth*scale*endScale)
        if(j&&r.normal.dot(path[j-1].normal)<0)r.normal.negate()
        for(let k=0;k<N;k++){
          const theta=2*Math.PI*k/N
          point.copy(r.center).addScaledVector(r.axis,Math.cos(theta)).addScaledVector(r.normal,Math.sin(theta))
          position.setXYZ(first+j*N+k,point.x,point.y,point.z)
        }
      }
    }
    position.needsUpdate=true
    geometry.computeVertexNormals()
  }
  function show(allow,enabled){
    let count=0
    for(const p of parts){
      p.visible=p.owners.some(allow)
      if(!p.visible)continue
      for(let i=p.start;i<p.end;i++)geometry.index.array[count++]=indices[i]
    }
    geometry.index.array.fill(0,count)
    geometry.index.needsUpdate=true
    geometry.setDrawRange(0,count)
    mesh.visible=enabled&&count>0
    update()
    return count>0
  }
  // Expose only geometry data to the offline audit.
  sections.set(mesh,parts)
  mesh.userData.ringSize=N
  return {show,update}
}
