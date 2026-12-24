import * as T from 'three'
import {barSize} from '../biomechanics/barbell.js'
export function add(group, geo, mat, x, y, z) {
  const mesh = new T.Mesh(geo, mat)
  mesh.position.set(x, y, z)
  group.add(mesh)
  return mesh
}
export function standard(c, metalness = 0.18, roughness = 0.52) {
  return new T.MeshStandardMaterial({ color: c, metalness, roughness })
}
export function gymMaterials(){
  const dark = standard(0x323943),
    metal = standard(0x98a3af, 0.54, 0.33),
    rubber = standard(0x191d24, 0.07),
    edge = standard(0x474e57),
    orange = standard(0xff681d)
  return {dark,metal,rubber,edge,orange}
}
// Hide only the plates and sleeves that obstruct the side view.
export function orientBar(bar,yaw,pitch){
  const profile=Math.abs(Math.cos(yaw*Math.PI/180))<.035&&Math.abs(pitch)<2
  for(const part of bar.children)part.visible=part.userData.shaftMark?!!bar.userData.contact:!profile||Math.abs(part.position.x)<.61
}
export function buildBar(bar,map) {
  const {dark,metal,rubber,edge,orange}=gymMaterials(),
    steel = standard(0xe1e6ed, 0.58, 0.25)
  const cylinder = (r, w, x, m) => {
    const obj = add(bar, new T.CylinderGeometry(r, r, w, 64), m, x, 0, 0)
    obj.rotation.z = Math.PI / 2
    return obj
  }
  const {length,collars,rings,shaft,sleeve,plate}=barSize
  const face=collars/2,end=length/2,disc=face+.030
  // A narrow witness mark on the shaft follows its own rotation.
  const mark=add(bar,new T.BoxGeometry(.12,.001,.002),orange,0,shaft/2,0)
  mark.userData.shaftMark=true
  mark.visible=false
  cylinder(shaft/2,collars,0,steel)
  const ringMat=standard(0xffba60,.18,.39)
  for (const s of [-1, 1]) {
    cylinder(shaft/2+.0001,face-.08,s*(face+.08)/2,metal)
    cylinder(shaft/2+.0003,.005,s*rings/2,ringMat)
    cylinder(sleeve/2,end-face,s*(end+face)/2,metal)
    cylinder(.042,.036,s*(face-.018),steel)
    cylinder(plate/2,.055,disc*s,rubber)
    cylinder(.217,.058,disc*s,dark)
    for (const dir of [-1, 1]) {
      const x = disc * s + dir * 0.03
      add(
        bar,
        new T.CircleGeometry(0.209, 64),
        new T.MeshStandardMaterial({ map }),
        x,
        0,
        0,
      ).rotation.y = (dir * Math.PI) / 2
      for (const [r, w, m] of [
        [0.214, 0.007, edge],
        [0.196, 0.002, orange],
        [0.079, 0.004, dark],
        [0.049, 0.004, edge],
      ]) {
        add(bar, new T.TorusGeometry(r, w, 8, 64), m, x, 0, 0).rotation.y =
          Math.PI / 2
      }
    }
    cylinder(0.044, 0.08, s * disc, metal)
    cylinder(0.039, 0.027, s * (disc+.054), orange)
    cylinder(0.033, 0.018, s * (disc+.077), rubber)
    cylinder(0.026, 0.012, s * (end-.008), steel)
    cylinder(0.02, 0.003, s * (end-.0015), dark)
    cylinder(0.012, 0.004, s * (end-.002), orange)
  }
}

export function dressBar(bar){
  const cv = document.createElement('canvas')
  cv.width = cv.height = 512
  const ctx = cv.getContext('2d')
  ctx.translate(256, 256)
  ctx.fillStyle = '#262b32'
  ctx.fillRect(-256, -256, 512, 512)
  for (let i = 0; i < 2; i++) {
    ctx.fillStyle = '#c0c4c8'
    ctx.textAlign = 'center'
    ctx.font = 'bold 29px Arial'
    ctx.fillText('M O T I O N', 0, -157)
    ctx.rotate(Math.PI / 2)
    ctx.font = 'bold 48px Arial'
    ctx.fillText('ML', 0, -151)
    ctx.rotate(Math.PI / 2)
  }
  const map = new T.CanvasTexture(cv)
  map.colorSpace = T.SRGBColorSpace
  map.userData.canvasTint = {r:.023,g:.028,b:.037}
  buildBar(bar,map)
}
