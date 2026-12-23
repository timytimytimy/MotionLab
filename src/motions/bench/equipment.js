import * as T from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import {add,standard,dressBar} from '../../render/barbell.js'
export {add,buildBar} from '../../render/barbell.js'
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
  dressBar(bar)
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
