import {standardView} from '../../render/view.js'
import {boneTints,jointColor} from '../../render/palette.js'
import {createLever,createPaths} from '../../render/guides.js'
import {Vector3} from 'three'
import {display} from './display.js'
import {barSize} from './dimensions.js'
import {joints} from './moments.js'
import {createEquipment} from './equipment.js'
export {buildBar} from './equipment.js'
import {categories,groupFor,studyColor} from './muscles.js'

const V=(...xyz)=>new Vector3(...xyz)
export const cameras=Object.fromEntries(display.cameras.map(c=>[c.id,c.pose]))
export function makeView(canvas,onCamera,avatarFactory,{equipment=createEquipment}={}){
  return standardView(canvas,onCamera,avatarFactory,{display,equipment,overlays,
    anatomy:{categories,groupFor,studyColor,
      boneTint:(base,mode)=>mode==='bones'?boneTints[base]??null:null}})
}

function overlays(scene,gear){
  const lever=createLever(scene)
  const elbows=createPaths(scene,'joint')
  const trace=createPaths(scene,'bar')
  const guides=document.getElementById('alignment')
  const wristGuide=document.getElementById('wristGuide')
  let side,alignment
  function update(pose,vis,samples){
    side=vis.arm
    alignment=vis.alignment&&!vis.isolate
    const arm=pose[side]
    if(vis.joint)lever(arm[vis.joint],arm.G,pose.simulation.chains[side].contacts[0].forceN,jointColor(joints,vis.joint),vis.loaded)
    else lever(null)
    elbows(vis.elbow,samples,rows=>[0,1].map(i=>rows.map(pair=>pair[i])))
    trace(vis.path,pose,p=>[-.456,.456].map(x=>[V(x,p.top,0),V(x,p.equipment.bar.bottomY,p.contact)]))
  }
  function project(pose,screen,yaw,pitch){
    const at=id=>yaw===cameras[id][0]&&pitch===cameras[id][1]
    wristGuide.hidden=!(alignment&&at('side'))
    guides.hidden=!(alignment&&at('head'))
    if(!wristGuide.hidden){
      const {E,W,M,extension}=pose[side]
      const xy=P=>{const {x,y}=screen(P);return x+' '+y}
      const line=(id,P,Q)=>document.getElementById(id).setAttribute('d','M'+xy(P)+' L'+xy(Q))
      line('continuation',W,V().copy(W).addScaledVector(V().copy(W).sub(E),.54))
      line('forearm',E,W)
      line('handAxis',W,M)
      const joint=document.getElementById('wristMark')
      joint.setAttribute('cx',screen(W).x)
      joint.setAttribute('cy',screen(W).y)
      const tag=document.getElementById('wristLabel')
      tag.style.left=(screen(W).x+26)+'px'
      tag.style.top=(screen(W).y-12)+'px'
      tag.textContent=(side==='l'?'左':'右')+'腕背伸 '+extension.toFixed(0)+'°'
    }
    if(!guides.hidden){
      for(const limb of ['l','r']){
        const {E,W}=pose[limb],e=screen(E),w=screen(W)
        document.getElementById('plumb-'+limb).setAttribute('d',`M${w.x} ${w.y} V${e.y} H${e.x}`)
        document.getElementById('actual-'+limb).setAttribute('d',`M${w.x} ${w.y} L${e.x} ${e.y}`)
      }
      const label=document.getElementById('ringScale')
      const left=screen(V(barSize.rings/2,pose.y,0)),right=screen(V(-barSize.rings/2,pose.y,0))
      label.hidden=!gear.bar.visible
      label.style.top=(left.y+16)+'px'
      label.style.left=left.x+'px'
      label.style.width=(right.x-left.x)+'px'
    }
    for(const limb of ['l','r']){
      const el=document.getElementById('mark-'+limb)
      if(el.hidden)continue
      const {x,y}=screen(V().copy(pose[limb].S).add(V((limb==='l'?1:-1)*.036,0,-.068)))
      el.style.transform=`translate(-50%,-50%) translate(${Math.round(x)}px,${Math.round(y)}px)`
    }
  }
  return {project,update}
}
