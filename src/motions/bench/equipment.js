import * as T from 'three'
import {barSize} from './dimensions.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
export function add(group, geo, mat, x, y, z) {
  const mesh = new T.Mesh(geo, mat)
  mesh.position.set(x, y, z)
  group.add(mesh)
  return mesh
}
function standard(c, metalness = 0.18, roughness = 0.52) {
  return new T.MeshStandardMaterial({ color: c, metalness, roughness })
}
export function buildBar(bar,map) {
  const dark = standard(0x323943),
    metal = standard(0x98a3af, 0.54, 0.33),
    rubber = standard(0x191d24, 0.07),
    edge = standard(0x474e57),
    orange = standard(0xff681d),
    steel = standard(0xe1e6ed, 0.58, 0.25)
  const cylinder = (r, w, x, m) => {
    const obj = add(bar, new T.CylinderGeometry(r, r, w, 64), m, x, 0, 0)
    obj.rotation.z = Math.PI / 2
    return obj
  }
  const {length,collars,rings,shaft,sleeve,plate}=barSize
  const face=collars/2,end=length/2,disc=face+.030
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

export function createEquipment(scene) {
  const bench = new T.Group(),
    bar = new T.Group(),
    floor = new T.Group()
  scene.add(bench, bar, floor)
  const dark = standard(0x323943),
    metal = standard(0x98a3af, 0.54, 0.33),
    rubber = standard(0x191d24, 0.07),
    edge = standard(0x474e57),
    orange = standard(0xff681d)
  const box = (w, h, d, x, y, z, m, r = 0.005) =>
    add(bench, new RoundedBoxGeometry(w, h, d, 2, r), m, x, y, z)
  box(0.299, 0.062, 1.23, 0, -0.032, 0.256, dark, 0.022)
  box(0.298, 0.006, 1.225, 0, -0.049, 0.256, orange, 0.003)
  box(0.265, 0.015, 1.178, 0, -0.07, 0.256, rubber)
  box(0.078, 0.074, 1.1, 0, -0.107, 0.256, edge)
  for (const z of [-0.198, 0.71]) {
    box(0.072, 0.193, 0.075, 0, -0.231, z, edge)
    box(0.5, 0.056, 0.075, 0, -0.341, z, dark)
    box(0.125, 0.048, 0.106, 0, -0.095, z, rubber)
    for (const s of [-1, 1]) {
      box(0.058, 0.068, 0.085, 0.237 * s, -0.341, z, rubber)
      box(0.007, 0.044, 0.064, 0.267 * s, -0.341, z, edge)
      for (const y of [-0.112, -0.335])
        add(
          bench,
          new T.CylinderGeometry(0.011, 0.011, 0.009, 6),
          metal,
          0.044 * s,
          y,
          z,
        ).rotation.z = Math.PI / 2
    }
  }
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
  const grid = new T.GridHelper(12, 60, 0x687180, 0x505965)
  grid.position.y = -0.376
  grid.material.transparent = true
  grid.material.opacity = 0.17
  floor.add(grid)
  const tex = document.createElement('canvas')
  tex.width = tex.height = 128
  const c = tex.getContext('2d'),
    grad = c.createRadialGradient(64, 64, 2, 64, 64, 64)
  grad.addColorStop(0, 'rgba(0,0,0,.86)')
  grad.addColorStop(1, 'rgba(0,0,0,0)')
  c.fillStyle = grad
  c.fillRect(0, 0, 128, 128)
  const shadow = new T.MeshBasicMaterial({
    map: new T.CanvasTexture(tex),
    userData: {skipCanvas:true},
    transparent: true,
    depthWrite: false,
  })
  for (const [x, z, w, h] of [
    [0, 0.3, 1.2, 2.25],
    [0, 0.71, 0.98, 0.4],
    [0, -0.2, 0.98, 0.4],
    [0.27, 0.91, 0.35, 0.48],
    [-0.27, 0.91, 0.35, 0.48],
  ])
    add(floor, new T.PlaneGeometry(w, h), shadow, x, -0.375, z).rotation.x =
      -Math.PI / 2
  return {bar,bench,floor,
    update(equipment,visible){
      bench.visible=visible.bench
      bar.visible=visible.bar&&!visible.isolate
      bar.position.fromArray(equipment.bar.position)
      bar.quaternion.fromArray(equipment.bar.rotation)
    }
  }
}
