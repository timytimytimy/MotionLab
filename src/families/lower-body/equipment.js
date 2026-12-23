import * as T from 'three'
import {add,dressBar,standard} from '../../render/barbell.js'
export function createEquipment(scene){
 const bar=new T.Group()
 dressBar(bar)
 const grid=new T.GridHelper(12,60,0x667180,0x596271)
 grid.material.transparent=true;grid.material.opacity=.075
 grid.position.y=-.011
 const platform=add(scene,new T.BoxGeometry(1.95,.032,.88),standard(0x282e37,.02,.8),0,-.021,.035)
 const pads=[1,-1].map(s=>{
  const pad=new T.Group()
  add(pad,new T.BoxGeometry(.115,.006,.275),standard(0x101419),0,-.001,.05)
  add(pad,new T.BoxGeometry(.089,.006,.006),standard(0xff874d),0,.001,.182)
  scene.add(pad)
  return [s,pad]
 })
 const line=new T.Line(new T.BufferGeometry().setFromPoints([new T.Vector3(),new T.Vector3()]),
   new T.LineDashedMaterial({color:0xff974d,dashSize:.029,gapSize:.019,transparent:true,opacity:.87,depthTest:false}))
 line.frustumCulled=false;line.renderOrder=10
 const dot=add(scene,new T.RingGeometry(.026,.036,36),new T.MeshBasicMaterial({color:0xff9348,side:T.DoubleSide}),0,.006,0)
 dot.rotation.x=-Math.PI/2
 scene.add(grid,bar,line)
 return {
  orient(cam,yaw,pitch){
   const profile=Math.abs(Math.cos(yaw*Math.PI/180))<.035&&Math.abs(pitch)<2
   grid.visible=Math.abs(pitch)>1
   for(const part of bar.children)part.visible=!profile||Math.abs(part.position.x)<.61
  },
  update({bar:load},vis,frame){
  bar.visible=vis.bar
  bar.position.fromArray(load.position)
  platform.visible=true
  for(const [s,pad] of pads){
   pad.position.x=s*frame.stance/200
   pad.rotation.y=s*frame.toe
  }
  dot.visible=line.visible=vis.line
  if(vis.line){
   dot.position.set(bar.position.x,.006,bar.position.z)
   line.geometry.setFromPoints([bar.position,dot.position]);line.computeLineDistances()
  }
 }}
}
