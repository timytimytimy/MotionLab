import * as T from 'three'
import {add} from './barbell.js'
const V=(...xyz)=>new T.Vector3(...xyz)

export function createLever(scene){
  // Draw the moment arm from the selected joint to the vertical load line.
  const lever = new T.Group()
  const ink = new T.MeshBasicMaterial({
    transparent: true,
    depthTest: false,
    depthWrite: false,
  })
  const anchor = add(lever, new T.SphereGeometry(0.012, 16, 12), ink, 0, 0, 0)
  const rod = add(
    lever,
    new T.CylinderGeometry(0.003, 0.003, 1, 10),
    ink,
    0,
    0,
    0,
  )
  const plumb = new T.Line(
    new T.BufferGeometry().setFromPoints([V(), V()]),
    new T.LineDashedMaterial({
      color: 0xfafafa,
      dashSize: 0.014,
      gapSize: 0.009,
      depthTest: false,
      transparent: true,
      depthWrite: false,
    }),
  )
  const arrow = new T.ArrowHelper(V(0, -1, 0), V(), 0.1, 0xffffff, 0.032, 0.021)
  lever.add(plumb, arrow)
  lever.traverse((o) => {
    o.frustumCulled = false
    o.renderOrder = 8
    if (o.material) {
      o.material.depthTest = false
      o.material.depthWrite = false
      o.material.transparent = true
    }
  })
  scene.add(lever)
  return (A,G,force,color,loaded)=>{
    lever.visible=!!A
    if(!A)return
    const dir=V(...force).normalize()
    const B=G.clone().addScaledVector(dir,A.clone().sub(G).dot(dir))
    arrow.setDirection(dir)
    ink.color.set(color)
    anchor.position.copy(A)
    rod.position.lerpVectors(A, B, 0.5)
    rod.scale.y = B.distanceTo(A)
    rod.visible = rod.scale.y > 1e-6
    if (rod.visible)
      rod.quaternion.setFromUnitVectors(
        V(0, 1, 0),
        B.clone().sub(A).normalize(),
      )
    arrow.position.copy(G)
    arrow.visible = loaded
    plumb.geometry.setFromPoints([G, B])
    plumb.computeLineDistances()
  }
}

// Paths are allocated on demand so the number of limbs and the number of
// points per trace can vary across motions. An unchanged sample set is reused.
export function createPaths(scene,kind){
  const dashed=kind==='bar'
  const group=new T.Group()
  scene.add(group)
  let previous
  return (visible,source,points)=>{
    group.visible=!!visible
    if(!visible||source===previous)return
    previous=source
    const paths=points(source)
    group.children.forEach((line,i)=>{line.visible=i<paths.length})
    paths.forEach((path,i)=>{
      let line=group.children[i]
      if(!line){
        const material=dashed?
          new T.LineDashedMaterial({color:0xff924d,dashSize:.018,gapSize:.013,transparent:true,opacity:.9,depthTest:false}):
          new T.LineBasicMaterial({color:0x52dfd4,transparent:true,opacity:.88,depthTest:false})
        line=new T.Line(new T.BufferGeometry(),material)
        line.renderOrder=dashed?3:4
        line.frustumCulled=false
        group.add(line)
      }
      if(line.geometry.attributes.position?.count!==path.length){
        line.geometry.dispose()
        line.geometry=new T.BufferGeometry()
      }
      line.geometry.setFromPoints(path)
      if(dashed)line.computeLineDistances()
    })
  }
}

export function createPlumb(scene){
 const line=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3()]),
   new T.LineDashedMaterial({color:0xff974d,dashSize:.029,gapSize:.019,transparent:true,opacity:.87,depthTest:false}))
 line.frustumCulled=false;line.renderOrder=10
 const dot=add(scene,new T.RingGeometry(.026,.036,36),new T.MeshBasicMaterial({color:0xff9348,side:T.DoubleSide}),0,.006,0)
 dot.rotation.x=-Math.PI/2
 scene.add(line)
 return (visible,origin)=>{
   dot.visible=line.visible=visible
   if(visible){
     dot.position.set(origin.x,.006,origin.z)
     line.geometry.setFromPoints([origin,dot.position])
     line.computeLineDistances()
   }
 }
}
