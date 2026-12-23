import {resolveLoads} from '../../simulation/kernel.js'
import {verticalMomentArm,verticalForce,samplePeaks} from '../../biomechanics/load.js'
import {handLoad} from './effort.js'
export const joints = ['S', 'E', 'W']
export const jointNames = { S: '肩', E: '肘', W: '腕' }
export const colors = { S: '#ff894e', E: '#57d4c5', W: '#9caaff' }
export const defaultMassKg = 100
export function readMass(kg = defaultMassKg) {
  if (
    typeof kg !== 'number' ||
    !Number.isFinite(kg) ||
    kg < 0 ||
    kg > 500 ||
    !Number.isInteger(kg * 10)
  )
    throw Error('总重应在 0–500 kg 之间，最多一位小数')
  return kg
}
export const handForce=kg=>verticalForce(kg,2)
export const armLength=verticalMomentArm
const xyz = p => [p.x,p.y,p.z]
export function armLoads(arm,kg,p,side) {
  const variable=p?.effort&&(p.effort.spread||p.effort.left!==50)
  const forceN=variable?handLoad(p,kg,side):[0,-handForce(kg),0]
  const points=Object.fromEntries(joints.map(k=>[k,xyz(arm[k])]))
  return {points,contacts:[{point:xyz(arm.G),forceN,
    path:[...joints],source:variable?'assumed-two-supports':'assumed-equal-grip'}]}
}
export const moments=(arm,kg,p,side)=>resolveLoads(armLoads(arm,kg,p,side)).magnitudesNm
export const sampleCycle=(geometry,params)=>samplePeaks({
  geometry,params,measure:(arm,s)=>moments(arm,1,params,s),keys:joints,sides:['l','r']
})
