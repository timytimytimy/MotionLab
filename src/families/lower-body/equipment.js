import {floorGrid,platformMaterials} from '../../render/environment.js'
import {createPlumb} from '../../render/guides.js'
import * as T from 'three'
import {add,dressBar,orientBar} from '../../render/barbell.js'
export function createEquipment(scene){
 const bar=new T.Group()
 dressBar(bar)
 const grid=floorGrid(-.011,{subtle:true})
 const materials=platformMaterials()
 const platform=add(scene,new T.BoxGeometry(1.95,.032,.88),materials.platform,0,-.021,.035)
 const pads=[1,-1].map(s=>{
  const pad=new T.Group()
  add(pad,new T.BoxGeometry(.115,.006,.275),materials.pad,0,-.001,.05)
  add(pad,new T.BoxGeometry(.089,.006,.006),materials.stripe,0,.001,.182)
  scene.add(pad)
  return [s,pad]
 })
 const plumb=createPlumb(scene)
 scene.add(grid,bar)
 return {
  orient(cam,yaw,pitch){
   grid.visible=Math.abs(pitch)>1
   orientBar(bar,yaw,pitch)
  },
  update({bar:load},vis,frame){
  bar.visible=vis.bar
  bar.position.fromArray(load.position)
  platform.visible=true
  for(const [s,pad] of pads){
   pad.position.x=s*frame.stance/200
   pad.rotation.y=s*frame.toe
  }
  plumb(vis.line,bar.position)
 }}
}
