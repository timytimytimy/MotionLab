import {verticalMomentArm,verticalForce,externalMoments,samplePeaks} from '../../biomechanics/load.js'
// kg, m, N, N·m. Each palm receives half of the downward gravitational load.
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
export const moments=(arm,kg)=>externalMoments(joints,arm,arm.G,handForce(kg))
export const sampleCycle=(geometry,params)=>samplePeaks({
  geometry,params,measure:arm=>moments(arm,1),keys:joints,sides:['l','r']
})
