import {physics} from '../biomechanics/human/physical.js'
import {bodyProfile} from './body.js'
import {anatomy} from '../biomechanics/human/body-spec.js'

const ref=bodyProfile()
const fields=['thigh','shin','torso','upper','lower','shoulder','hip']
export const defaults=Object.freeze({height:ref.dimensions.height,kg:anatomy.mass.kg,power:1,gripN:physics.gripN,
 ...Object.fromEntries(fields.map(k=>[k,1]))})
export function personalBody(input={}){
 const profile={...defaults,...input}
 for(const [k,v] of Object.entries(profile)){
  const [a,b]=({height:[1.35,2.2],kg:[30,220],power:[.5,3],gripN:[0,3000]})[k]??[.8,1.2]
  if(!Object.hasOwn(defaults,k)||!Number.isFinite(v)||v<a||v>b)throw RangeError('人体参数 '+k+' 范围 '+a+'–'+b)
 }
 // Normalize the hip-to-neck and leg shares jointly to preserve total stature.
 const h=profile.height/defaults.height
 const pos=k=>ref.nodes.find(n=>n.name===k).translation
 const hip=pos('thigh_l').map((x,i)=>i?x:0)
 const torso=ref.axes.neck_01.position[1]-ref.axes.thigh_l.position[1]
 const {thigh,shin}=ref.dimensions
 const norm=(torso+thigh+shin)/(torso*profile.torso+thigh*profile.thigh+shin*profile.shin)
 const scale=Object.fromEntries(fields.map(k=>[k,h*profile[k]*(['torso','thigh','shin'].includes(k)?norm:1)]))
 scale.h=h
 const body=structuredClone(ref)
 const world={}
 for(const n of body.nodes){
  const k=n.name
  const factor=/^thigh/.test(k)?scale.hip:/^shin/.test(k)?scale.thigh:/^foot/.test(k)?scale.shin:
   /^spine|^neck_01/.test(k)?scale.torso:/^(scapula|clavicle|upper_arm)/.test(k)?scale.shoulder:
   /^forearm/.test(k)?scale.upper:/^(radius|hand)/.test(k)?scale.lower:h
  n.translation=n.translation.map((v,i)=>k==='spine_01'?(v-hip[i])*scale.torso+hip[i]*scale.hip:v*factor)
  world[k]=n.translation.map((v,i)=>v+(world[n.parent]?.[i]??0))
  if(body.axes[k])body.axes[k].position=world[k]
 }
 for(const s of ['l','r']){
  body.landmarks.ac[s]=ref.landmarks.ac[s].map((v,i)=>world.spine_05[i]+(v-ref.axes.spine_05.position[i])*scale.shoulder)
  body.palms[s]=ref.palms[s].map(x=>x*h)
 }
 body.surface={...body.surface,height:profile.height,outer:ref.surface.outer*scale.shoulder,
  torsoScale:scale.torso,shoulderScale:scale.shoulder,footScale:h}
 const m=anatomy.mass
 // Relative volumes, followed by a single mass constraint. Arm masses per side.
 const mass={pelvis:m.pelvis*scale.hip**3,trunk:m.trunk*scale.torso*scale.shoulder*h,
  thigh:m.thigh*scale.thigh**3,shin:m.shin*scale.shin**3,patella:m.patella*scale.shin**3,foot:m.foot*h**3,
  upperArm:m.arms*.275*scale.upper**3,forearm:m.arms*.15*scale.lower**3,hand:m.arms*.075*h**3}
 const total=Object.entries(mass).reduce((a,[k,v])=>a+v*(['pelvis','trunk'].includes(k)?1:2),0)
 for(const k of Object.keys(mass))mass[k]*=profile.kg/total
 mass.arms=2*(mass.upperArm+mass.forearm+mass.hand)
 mass.kg=profile.kg
 const factors={pelvis:scale.hip,spine:scale.torso,upperArm:scale.upper,forearm:scale.lower,knee:scale.shin,...scale}
 const radii=Object.fromEntries(Object.entries(anatomy.radii).map(([k,a])=>[k,a.map(v=>v*(factors[k]??h))]))
 const extrapolated=fields.some(k=>Math.abs(scale[k]/h-1)>.05)
 return {...bodyProfile(body),personal:{profile,scale,mass,radii,extrapolated}}
}
