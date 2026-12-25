import {add,sub,mul,cross,norm} from '../../../packages/engine/motor.js'
import {headPath,routeRadius} from './socket.js'
import {anatomy} from './body-spec.js'
import {humeralStation} from './shoulder-frame.js'

// Mesh cross-section centres (mm) between the anterior axillary fold
// and the shoulder. Keep the two original force budgets, divide the
// sternal budget in the native thoracic bundles' area ratio.
const stern='pectoralis_major_sternocostal',clav='pectoralis_major_clavicular'
const rows=[
 [stern,stern,'胸大肌胸肋部',[-31.033,-43.720,49.363],60,[12.4,-22.2,-3.2],683/1254],
 [clav,clav,'胸大肌锁骨部',[-29.643,-17.693,44.763],70,[12.2,-35.7,-2.7],1],
 ['pectoralis_major_abdominal',stern,'胸大肌下束',[-31.378,-94.126,87.200],48,[12.2,-25.4,0],571/1254]
]
const origins=Object.fromEntries(anatomy.shoulder.map(([k,,F,x,y,z])=>[k,{F,x,y,z}]))
export function pectoralPaths(s,scale,hum,anterior,lateral,transform=(_,v)=>v){
 const sign=s==='l'?1:-1
 const vec=(x,y,z)=>[x*sign*scale.shoulder,y*scale.torso,z*scale.shoulder]
 return rows.map(([id,group,label,guide,t,station,fraction])=>{
  const {F,x,y,z}=origins[group]
  const bone=group===clav?'clavicle':'spine_05'
  const start=transform(bone,vec(x,y,z))
  const origin=transform(bone,mul(vec(...guide),.001))
  const offset=humeralStation(mul(station,.001),[0,-1,0],[0,0,1],[1,0,0])
  const insert=mul(add(add(mul(hum,t*.001),anterior,offset[2]),lateral,offset[0]),scale.upper)
  const radius=Math.min(routeRadius(group)*scale.shoulder,norm(origin),norm(insert))
  const path=headPath(origin,insert,radius)
  return {...path,id,label,group,F:F*fraction,start,origin,insert,
   length:norm(sub(start,origin))+path.length,arm:cross(insert,path.pull)}
 })
}
