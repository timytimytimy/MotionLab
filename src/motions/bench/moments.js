// kg, m, N, N·m. Each palm receives half of the downward gravitational load.
export const joints = ['S', 'E', 'W']
export const jointNames = { S: '肩', E: '肘', W: '腕' }
export const colors = { S: '#ff894e', E: '#57d4c5', W: '#9caaff' }
export function readMass(kg = 100) {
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
export const handForce = (kg) => (kg * 9.81) / 2
// |(G - J) × (0, -F, 0)| = F times the horizontal lever arm.
export function armLength(point, grip) {
  return Math.hypot(grip.x - point.x, grip.z - point.z)
}
export function moments(arm, kg) {
  const F = handForce(kg)
  return Object.fromEntries(
    joints.map((k) => [k, F * armLength(arm[k], arm.G)]),
  )
}
// Geometry is independent of mass. Keep both sides per kg for immediate rescaling.
export function sampleCycle(geometry, p) {
  const result = {}
  for (const s of ['l', 'r'])
    result[s] = Object.fromEntries(
      joints.map((k) => [k, { values: [], peak: 0, time: 0 }]),
    )
  for (let i = 0; i <= 400; i++) {
    const t = i / 400,
      pose = geometry(p, t)
    for (const s of ['l', 'r']) {
      const row = moments(pose[s], 1)
      for (const k of joints) {
        const f = result[s][k]
        f.values.push(row[k])
        if (row[k] > f.peak + 1e-12) {
          f.peak = row[k]
          f.time = t
        }
      }
    }
  }
  return result
}
