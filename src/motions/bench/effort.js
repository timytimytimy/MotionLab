import {twoSupports,muscleScales} from '../../biomechanics/human/contacts.js'
import spec from './wasm/model.json' with {type:'json'}
import {defaultStrength} from './capacity.js'

export const groups={
  major:['胸大肌',['PectoralisMajorClavicle_S','PectoralisMajorThorax_I','PectoralisMajorThorax_M']],
  front:['三角肌前束',['DeltoideusClavicle_A']],
  long:['肱三头肌长头',['TRIlong']],
  minor:['胸小肌',['PectoralisMinor']],
  serratus:['前锯肌',['SerratusAnterior_I','SerratusAnterior_M','SerratusAnterior_S']],
  rhomboid:['菱形肌',['Rhomboideus_S','Rhomboideus_I']]
}
export const neutral=Object.freeze({left:50,spread:0,muscle:'major',side:'both',capacity:100})
export function readEffort(raw){
  if(!raw||typeof raw!=='object'||Array.isArray(raw))throw Error('发力参数无效')
  const {left,spread,muscle,side,capacity}={...neutral,...raw}
  for(const [x,a,b] of [[left,40,60],[spread,-20,20],[capacity,40,100]])
    if(!Number.isInteger(x)||x<a||x>b)throw RangeError('发力参数越界')
  if(!['both','l','r'].includes(side)||typeof muscle!=='string'||!Object.hasOwn(groups,muscle))
    throw Error('肌群或侧别无效')
  if(raw.fixedCapacity!==undefined&&typeof raw.fixedCapacity!=='boolean')throw Error('固定力量参数无效')
  return {left,spread,muscle,side,capacity,...(raw.fixedCapacity?{fixedCapacity:true}:{})}
}
export const asym=e=>!!e&&(e.left!==50||e.side!=='both'&&e.capacity<100)
export const changed=e=>!!e&&(e.fixedCapacity===true||e.left!==50||e.spread!==0||e.capacity!==100)
export function handLoad(p,kg,side){
  const {left,spread}=p.effort??neutral,spanM=p.grip/100,weightN=kg*9.81
  const forces=twoSupports({spanM,centerM:spanM*(left-50)/100,weightN,spreadN:weightN*spread/200})
  return side==='l'?forces.positive:forces.negative
}
export function demandFor(p,side='r',strength=defaultStrength){
  if(!['l','r'].includes(side))throw Error('未知侧别')
  const e=p.effort??neutral
  const [x,y]=handLoad(p,100,side)
  const limited=e.side==='both'||e.side===side?groups[e.muscle][1]:[]
  const scales=muscleScales(spec.muscles,strength,limited,e.capacity/100)
  // Mirror the left force into the right arm model, then rotate [y,-z,-x].
  return {forceN:[y,0,side==='l'?x:-x],scales}
}
