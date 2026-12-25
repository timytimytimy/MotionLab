import * as T from 'three'
import {add,standard} from './barbell.js'

export function floorGrid(y,{subtle=false}={}){
  const grid=new T.GridHelper(12,60,0x687180,0x505965)
  grid.position.y=y
  grid.material.transparent=true
  grid.material.opacity=subtle ? .075 : .17
  return grid
}
export function platformMaterials(){
  return {platform:standard(0x282e37,.02,.8),pad:standard(0x101419),stripe:standard(0xff874d)}
}
export function floorShadows(floor,y,footprints){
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
  for(const [x,z,w,h] of footprints)
    add(floor,new T.PlaneGeometry(w,h),shadow,x,y,z).rotation.x=-Math.PI/2
}
