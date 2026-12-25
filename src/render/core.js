import * as T from 'three'

const palette=[0xff754f,0x52d5cc,0xe3aaee]
const tau=2*Math.PI
function surface(color,opacity){
 const mat=new T.MeshStandardMaterial({color,transparent:true,opacity,side:T.DoubleSide,
  roughness:.68,depthTest:false,depthWrite:false})
 mat.forceSinglePass=true
 return mat
}
// Two asymmetric domes meet at a pale central tendon. The costal rim
// stays attached to the chest as drive flattens the central surface.
function membrane(parent,floor,rig){
 const geom=new T.BufferGeometry(),n=56,rings=14
 const xyz=new T.BufferAttribute(new Float32Array((1+n*rings)*3),3)
 const colors=new T.BufferAttribute(new Float32Array(xyz.count*3),3)
 const idx=[]
 const vertex=(i,k)=>i===0?0:1+(i-1)*n+k%n
 for(let i=1;i<=rings;i++)for(let k=0;k<n;k++){
  const a=vertex(i,k),b=vertex(i,k+1),c=vertex(i-1,k),d=vertex(i-1,k+1)
  idx.push(a,c,b)
  if(i>1)idx.push(b,c,d)
 }
 geom.setIndex(idx);geom.setAttribute('position',xyz);geom.setAttribute('color',colors)
 const mat=surface(0xffffff,.88);mat.vertexColors=true
 const mesh=new T.Mesh(geom,mat)
 mesh.name=floor?'pelvic_floor':'diaphragm'
 mesh.frustumCulled=false;mesh.renderOrder=floor?12:11
 parent.add(mesh)
 const rest=new T.Vector3().setFromMatrixPosition(rig.skeleton.boneInverses[rig.skeleton.bones.indexOf(parent)].clone().invert())
 mesh.position.copy(new T.Vector3(0,floor?.803:1.088,floor ? .07 : .105).sub(rest))
 const tint=new T.Color(palette[floor?2:1])
 const pale=new T.Color(0xeafbf4)
 for(let i=0;i<=rings;i++)for(let k=0;k<n;k++){
  const color=tint.clone().lerp(pale,!floor&&i<=5 ? .7 : .06*(k%3))
  colors.setXYZ(vertex(i,k),color.r,color.g,color.b)
 }
 return (travel,drive)=>{
  mat.opacity=.62+.33*drive
  for(let i=0;i<=rings;i++)for(let k=0;k<n;k++){
   const r=i/rings,u=r*Math.cos(tau*k/n),v=r*Math.sin(tau*k/n)
   const crown=(1-r*r)
   const height=floor?(-.034+travel)*crown+.009*v:
     (.068+.026*Math.sin(Math.PI*Math.abs(u))-.009*u-travel)*crown+.039*v
   xyz.setXYZ(vertex(i,k),u*(floor ? .078 : .12),height,v*(floor ? .062 : .087))
  }
  xyz.needsUpdate=true
  geom.computeVertexNormals()
 }
}

// Reuse the actual bilateral BodyParts3D mesh, UV cell membership and skin
// weights. Only the deep view copy changes, never the source GLB.
function abdominal(scene,rig,source,cells,whole){
 const ids=[],indices=[],mapping=new Map(),attrs=source.attributes
 for(let j=0;j<whole.count;j+=3){
  const i=whole.getX(j)
  if(cells[Math.floor(attrs.palette.getX(i)*512)]!=='transversus_abdominis')continue
  for(let k=j;k<j+3;k++){
   const v=whole.getX(k)
   if(!mapping.has(v)){mapping.set(v,ids.length);ids.push(v)}
   indices.push(mapping.get(v))
  }
 }
 const g=new T.BufferGeometry()
 for(const key of ['position','skinIndex','skinWeight']){
  const src=attrs[key],size=src.itemSize,arr=new src.array.constructor(ids.length*size)
  ids.forEach((v,i)=>arr.set(src.array.subarray(size*v,size*(v+1)),size*i))
  g.setAttribute(key,new T.BufferAttribute(arr,size,src.normalized))
 }
 g.setIndex(indices)
 const pos=g.attributes.position,rest=pos.array.slice()
 const mat=surface(palette[0],.45)
 const obj=new T.SkinnedMesh(g,mat)
 obj.name='transversus_abdominis';obj.bind(rig.skeleton,new T.Matrix4())
 obj.renderOrder=10;obj.frustumCulled=false
 scene.add(obj)
 return {obj,move(stroke,drive){
  mat.opacity=.27+.49*drive
  mat.color.setHex(palette[0]).lerp(new T.Color(0xff351f),drive)
  for(let i=0;i<pos.count;i++){
   const [x,y,z]=[rest[3*i],rest[3*i+1],rest[3*i+2]]
   const band=Math.sin(Math.PI*T.MathUtils.clamp((y-.81)/.377,0,1))
   const w=band*band*stroke
   pos.setXYZ(i,x-w*x/.13,y,.105+(z-.105)*(1-w/.11))
  }
  pos.needsUpdate=true;g.computeVertexNormals()
 }}
}
export function coreLayer(scene,rig,source,cells,whole){
 const {bones}=rig
 const wall=abdominal(scene,rig,source,cells,whole)
 const dome=membrane(bones.spine_04,false,rig),floor=membrane(bones.pelvis,true,rig)
 const parts=[wall.obj,bones.spine_04.getObjectByName('diaphragm'),bones.pelvis.getObjectByName('pelvic_floor')]
 const joint=new T.SphereGeometry(.008,10,8)
 const rod=new T.CylinderGeometry(.003,.003,1,7)
 const Y=new T.Vector3(0,1,0),ivory=new T.MeshBasicMaterial({color:0xffe6be,transparent:true,depthTest:false,depthWrite:false})
 for(const name of ['pelvis','spine_01','spine_02','spine_03','spine_04','spine_05','neck_01','neck_02','head']){
  const b=bones[name],dot=new T.Mesh(joint,ivory)
  dot.renderOrder=14;b.add(dot);parts.push(dot)
  if(name==='pelvis')continue
  const line=new T.Mesh(rod,ivory)
  line.position.copy(b.position).multiplyScalar(.5)
  line.scale.y=b.position.length()
  line.quaternion.setFromUnitVectors(Y,b.position.clone().normalize())
  line.renderOrder=13;b.parent.add(line);parts.push(line)
 }
 for(const part of parts)part.material.userData.coreLayer=true
 let previous
 return frame=>{
  const c=frame?.core
  for(const part of parts)part.visible=!!c?.show
  if(!c?.show||previous===c)return
  previous=c
  wall.move(c.travel[0],c.drives[0])
  dome(c.travel[1],c.drives[1]);floor(c.travel[2],c.drives[2])
 }
}
