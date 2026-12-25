import {studyTints} from '../../render/palette.js'
// Educational overlays. They do not solve for muscle tension or estimate EMG.
export const categories = [
  { title: '主动力肌', role: 'primary', match: /^pectoralis_major|^triceps_/ },
  {
    title: '辅助肌',
    role: 'assist',
    match: /^deltoid_anterior|deltoid_lateral|coracobrachialis|anconeus|teres_major/,
  },
  {
    title: '肩胛稳定肌',
    role: 'stabilizer',
    match: /^(pectoralis_minor|rhomboids|trapezius_.*|serratus_anterior|levator_scapulae)$/,
  },
  {
    title: '拮抗肌',
    role: 'antagonist',
    match: /biceps_brachii|deltoid_posterior|latissimus_dorsi/,
  },
  {
    title: '肩袖',
    role: 'rotator',
    match: /infraspinatus|subscapularis|supraspinatus|teres_minor/,
  },
]
export const studies = {
  retraction: { title: '后缩肌群', muscles: ['trapezius_middle', 'rhomboids'] },
  middle: { title: '中斜方肌', muscles: ['trapezius_middle'] },
  deep: { title: '菱形肌', muscles: ['rhomboids'] },
  raise: {
    title: '上提肌群',
    muscles: ['trapezius_upper', 'levator_scapulae'],
  },
  rotate: {
    title: '上回旋肌群',
    muscles: ['serratus_anterior', 'trapezius_lower', 'trapezius_upper'],
  },
}
export const groupFor = (base) =>
  categories.findIndex((c) => c.match.test(base))
export function studyColor(id, name) {
  const index = studies[id].muscles.indexOf(name)
  if (index < 0) return null
  return studyTints[index]
}
// Interpolate only visual emphasis. Stage, pose, and muscle role are illustrative.
export function highlight(name, arm, depth, t) {
  if (name === 'serratus_anterior')
    return 0.52 + 0.28 * (1 - depth) + (0.2 * Math.max(0, arm.up)) / 32
  if (name === 'rhomboids' || name === 'trapezius_middle')
    return 0.5 + (0.5 * Math.max(0, arm.retract)) / 20
  if (name === 'trapezius_upper' || name === 'levator_scapulae')
    return 0.4 + (0.6 * Math.max(0, arm.lift)) / 25
  if (name === 'trapezius_lower')
    return 0.55 + (0.45 * Math.max(0, arm.up)) / 32
  return (
    0.75 +
    0.25 *
      (t > 0.56 ? Math.sin(((t - 0.56) * Math.PI) / 0.44) ** 2 : depth * 0.4)
  )
}

// All other selected muscles use the same phase-dependent emphasis.
const special = [...new Set(Object.values(studies).flatMap(s=>s.muscles))]
export function muscleHighlights(arm,k,t){
  return Object.fromEntries(['default',...special].map(name=>[name,highlight(name,arm,k,t)]))
}
