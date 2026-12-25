import {BufferAttribute,BufferGeometry,DoubleSide,Mesh,MeshBasicMaterial,Color} from 'three'

const clamp=x=>Math.max(0,Math.min(1,x))
function ramp(x,a,b){
  const t=clamp((x-a)/(b-a))
  return t*t*(3-2*t)
}

// The rest coordinates are local to Portrait V2, in metres. Move the visual
// jaw around the ears. Leave the simulated mandible, head and neck alone.
export function speechRig(head){
  const p=head.geometry.attributes.position
  const vertices=[]
  for(let i=0;i<p.count;i++){
    const x=p.getX(i),y=p.getY(i),z=p.getZ(i),u=Math.abs(x)
    if(y>.012||z<.026)continue
    const face=ramp(z,.026,.084)*ramp(u,.069,.023)
    const lip=ramp(u,.029,.014)*ramp(z,.088,.103)
    const line=-.01365-.0015*(u/.026)**2
    const lower=ramp(y,line+.0002,line-.00045)
    const jaw=face*(lower*lip+(1-lip)*ramp(y,-.009,-.044))
    const upper=lip*(1-lower)*ramp(y,.005,-.009)
    const corner=lip*ramp(y,-.039,-.021)*ramp(y,.005,-.009)
    if(jaw+upper+corner>0)vertices.push({i,x,y,z,jaw,upper,corner})
  }
  const inside=mouthInterior()
  head.add(inside)
  let last=0,wide=0
  return (opening=0,spread=0)=>{
    const a=clamp(opening),s=Math.min(a*4,clamp(spread))
    if(a===last&&wide===s)return false
    last=a;wide=s
    const angle=.148*a,cos=Math.cos(angle),sin=Math.sin(angle)
    for(const {i,x,y,z,jaw,upper,corner} of vertices){
      const dy=(cos-1)*(y-.03)-sin*(z-.028)
      const dz=sin*(y-.03)+(cos-1)*(z-.028)
      p.setXYZ(i,x*(1+corner*(.12*s-.035*a)),
        y+jaw*dy+upper*.0025*a+corner*.001*s,
        z+jaw*dz+corner*(.001*a-.0015*s))
    }
    p.needsUpdate=true
    inside.visible=a>.025
    inside.scale.set(1+.09*s,a,1)
    return true
  }
}

// Recessed, curved opening with shaded upper teeth and tongue. It shares
// the pose and visibility of the head and disappears completely at rest.
function mouthInterior(){
  const positions=[],colors=[],indices=[]
  const rows=[[0,0x421b18],[.09,0xc9b6a6],[.26,0xe6d6c5],[.27,0x361717],
    [.61,0x230d10],[.85,0x713538],[1,0x421b18]]
  const n=32
  for(let i=0;i<=n;i++){
    const x=i/n*2-1
    for(const [j,[t,tint]] of rows.entries()){
      const y=(.0019-.015*t)*Math.sqrt(1-x*x)
      positions.push(x*.024,y,.1069-.0089*x*x-.007*t)
      const c=new Color(tint).multiplyScalar(1-.92*x*x)
      colors.push(c.r,c.g,c.b)
      if(i&&j){
        const k=i*rows.length+j,l=k-rows.length
        indices.push(l-1,k-1,k,l-1,k,l)
      }
    }
  }
  const g=new BufferGeometry()
  g.setAttribute('position',new BufferAttribute(new Float32Array(positions),3))
  g.setAttribute('color',new BufferAttribute(new Float32Array(colors),3))
  g.setIndex(indices)
  g.computeVertexNormals()
  const mesh=new Mesh(g,new MeshBasicMaterial({vertexColors:true,side:DoubleSide,toneMapped:false}))
  mesh.name='portrait-mouth'
  mesh.position.y=-.0135
  mesh.visible=false
  return mesh
}
