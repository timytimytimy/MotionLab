import * as T from 'three'

// Display-only mannequin fitted to the head envelope of human-muscle-rig 1.1.
// Rings in mm from chin to crown: height, half breadth, back, front.
const profile=[
  [0,0,151,151],[4,22,127,171],[14,37,100,179],[25,51,80,176],
  [42,59,59,176],[57,63,29,175],[72,69,1,173],[89,74,-16,174],
  [110,76,-24,173],[128,78,-25,176],[154,79,-20,173],
  [178,75,-10,164],[199,65,6,148],[217,45,29,126],[227,24,53,104],[231,0,78,78]
]
function section(h){
  const i=profile.findIndex(row=>row[0]>h)
  if(i===-1)return profile.at(-1)
  const a=profile[i-1],b=profile[i],c=profile[i-2]??a,d=profile[i+1]??b
  const span=b[0]-a[0],t=(h-a[0])/span
  return a.map((v,k)=>T.MathUtils.lerp(v,b[k],t*t*(3-2*t))+
    t*(1-t)*span*((1-t)*(b[k]-c[k])/(b[0]-c[0])-t*(d[k]-v)/(d[0]-a[0])))
}

const ramp=T.MathUtils.smoothstep
const bell=(v,width)=>Math.exp(-((v/width)**2))
const hair=new T.Color(0x302c30),skin=new T.Color(0xdaa283)
const lip=new T.Color(0xb96858),shade=new T.Color(0x874c45)
function face(x,h,c){
  const u=Math.abs(x),eye=u-31
  const lid=109+.014*eye*eye
  const brow=125-.012*(u-34)**2
  const mouth=40+.006*u*u
  const lips=bell(u,21)*bell(h-mouth,6.5)
  c.lerp(lip,.13*bell(eye,25)*bell(h-84,19)).lerp(shade,.19*bell(eye,20)*bell(h-114,12))
    .lerp(lip,lips).lerp(shade,.92*bell(u,22)*bell(h-mouth,1.6))
    .lerp(hair,bell(eye,15)*bell(h-lid,1.5))
    .lerp(hair,bell(eye,19)*bell(h-brow,3.3))
    .lerp(shade,.85*bell(u-8,4)*bell(h-73,2.5))
  return 5*bell(u-38,22)*bell(h-89,18) // cheek
    -6*bell(eye,20)*bell(h-113,13)+3*bell(eye,23)*bell(h-126,8)
    +4*bell(eye,15)*bell(h-111,6)
    +13*bell(u,10)*bell(h-93,27)+10*bell(u,11)*bell(h-81,10)
    +7*bell(u-11,6)*bell(h-77,6)
    +5*lips-3*bell(h-mouth,1.8)*bell(u,22)-2*bell(h-27,4)*bell(u,19)
}

// One opaque mesh, including ears. The colour field is baked only on load.
function mannequin(shell,rig,cells){
  const joint=rig.skeleton.bones.indexOf(rig.bones.head)
  if(!shell||joint<0)return null
  const {position,palette}=shell.attributes
  const box=new T.Box3(),v=new T.Vector3()
  for(let i=0;i<position.count;i++){
    if(cells[Math.floor(palette.getX(i)*512)]==='head')box.expandByPoint(v.fromBufferAttribute(position,i))
  }
  if(box.isEmpty())return null
  const {min,max}=box
  const points=[],colors=[],indices=[]
  function grid(cols,rows,point){
    const start=points.length/3
    for(let j=0;j<=rows;j++)for(let i=0;i<cols;i++){
      const [x,h,z,c]=point(i/cols,j/rows)
      points.push(T.MathUtils.lerp(min.x,max.x,.5+x/166),
        T.MathUtils.lerp(min.y,max.y,h/231),T.MathUtils.lerp(min.z,max.z,(z+25)/219))
      colors.push(c.r,c.g,c.b)
      if(j===rows)continue
      const p=start+j*cols+i,q=start+j*cols+(i+1)%cols
      indices.push(p,q,p+cols,q,q+cols,p+cols)
    }
  }
  grid(104,104,(s,t)=>{
    // Concentrate samples around the face.
    const a=(s-.5)*2*Math.PI,theta=a-.54*Math.sin(a)
    const h=t*231,[,w,back,front]=section(h)
    const side=Math.sin(theta),f=Math.cos(theta)
    const c=skin.clone()
    let x=w*side,z=(front+back)/2+(front-back)*f/2
    if(f>0)z+=ramp(f,0,.7)*(face(x,h,c)+15*side*side*ramp(h,20,75))
    const line=70+65*ramp(f,-.98,.38)+33*ramp(f,.48,.82)
      +4*Math.sin(3*theta)+3*Math.cos(7*theta)
    const fringe=ramp(h-line,-4,2)
    const volume=fringe*(2+9*ramp(h,155,220))
    const sweep=x*.49+Math.sin(z*.032+side)*2-h*.18+z*.13
    c.lerp(hair,fringe).multiplyScalar(1+fringe*(.09*Math.cos(sweep)+.06*Math.cos(sweep*1.45)+.18*side))
    return [x+volume*side*w/80,h+volume*ramp(h,165,224),z+volume*f*w/80,c]
  })
  for(const sign of [-1,1])grid(32,22,(s,t)=>{
    const a=2*Math.PI*s,b=(t-.5)*Math.PI
    const r=Math.cos(b),y=Math.sin(b)
    const hollow=bell(y,.53)*bell(Math.cos(a),.56)
    const c=skin.clone().lerp(shade,.43*hollow)
    return [sign*(73+5*y)+(12-5*hollow)*Math.sin(a)*r,103+29*y,81+15*Math.cos(a)*r-5*y,c]
  })
  const g=new T.BufferGeometry()
  g.setIndex(indices)
  g.setAttribute('position',new T.Float32BufferAttribute(points,3))
  g.setAttribute('color',new T.Float32BufferAttribute(colors,3))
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
