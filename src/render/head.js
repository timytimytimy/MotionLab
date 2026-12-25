import * as T from 'three'
import male from '../../assets/athletic-head.json' with {type:'json'}

// MakeHuman / MPFB hm08 (CC0). See assets/male-head.NOTICE.md.
// Normalized to the head cell in bind space. One opaque draw on both renderers.
function decode(s){
  return Uint8Array.from(atob(s),c=>c.charCodeAt(0))
}
function mannequin(shell,rig,cells){
  const joint=rig.skeleton.bones.indexOf(rig.bones.head)
  if(!shell||joint<0)return null
  const {position,palette}=shell.attributes
  const box=new T.Box3(),v=new T.Vector3()
  for(let i=0;i<position.count;i++){
    if(cells[Math.floor(palette.getX(i)*512)]==='head')box.expandByPoint(v.fromBufferAttribute(position,i))
  }
  if(box.isEmpty())return null
  const size=box.getSize(v)
  const points=new Float32Array(new Int16Array(decode(male.position).buffer))
  const colors=new Float32Array(decode(male.color))
  const tint=new T.Color()
  for(let j=0;j<points.length;j+=3){
    points[j]=box.min.x+(.5+points[j]/20000)*size.x
    points[j+1]=box.min.y+points[j+1]/20000*size.y
    points[j+2]=box.min.z+points[j+2]/20000*size.z
    tint.setRGB(colors[j]/255,colors[j+1]/255,colors[j+2]/255,T.SRGBColorSpace).toArray(colors,j)
  }
  const g=new T.BufferGeometry()
  g.setIndex(new T.BufferAttribute(new Uint16Array(decode(male.indices).buffer),1))
  g.setAttribute('position',new T.BufferAttribute(points,3))
  g.setAttribute('color',new T.BufferAttribute(colors,3))
  g.computeVertexNormals()
  g.applyMatrix4(rig.skeleton.boneInverses[joint])
  const head=new T.Mesh(g,new T.MeshStandardMaterial({vertexColors:true,roughness:.84}))
  head.name='mannequin-head'
  head.visible=false
  rig.bones.head.add(head)
  return head
}

// Remove only the two covered structures, so the nose and jaw never clip
// through the display mesh. Preserve all cervical and shoulder landmarks.
export function headLayer(meshes,rig,cells){
  const head=mannequin(meshes.shell?.geometry,rig,cells)
  if(!head)return ()=>false
  const bones=meshes.bones.geometry,whole=bones.index
  const {palette}=bones.attributes
  const kept=[]
  for(let i=0;i<whole.count;i+=3){
    const base=cells[Math.floor(palette.getX(whole.getX(i))*512)]
    if(base==='skull'||base==='mandible')continue
    kept.push(whole.getX(i),whole.getX(i+1),whole.getX(i+2))
  }
  const covered=new T.BufferAttribute(new whole.array.constructor(kept),1)
  return enabled=>{
    head.visible=enabled
    bones.setIndex(enabled?covered:whole)
    return enabled
  }
}
