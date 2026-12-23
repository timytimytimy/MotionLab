import { defaults, sides, validate, version } from './solver.js'
import optimum from './optimum.json' with { type: 'json' }
function solution(name, { grip, touch, flare, palm }, description) {
  return {
    name,
    bar: { grip, touch, anchor:palm, follow:true },
    arm: { flare, palm },
    hint:
      description +
      `握距 ${grip} cm，落点 ${touch} cm，开肘偏好 ${flare}°，腕背伸 ${palm}°。`,
  }
}
export const presets = {
  narrow: {
    name: '握距过窄',
    bar: { grip: 48 },
    hint: '握距 48 cm，较默认窄 28 cm。对比底部的前臂方向和肘部力矩。',
  },
  wide: {
    name: '握距过宽',
    bar: { grip: 84 },
    hint: '握距 84 cm，较默认宽 8 cm。观察握点与肩关节的横向距离。',
  },
  wrist: {
    name: '手腕过于直立',
    arm: { palm: 0 },
    hint: '腕背伸 0°。点「看底部」，切换「固定落点」，比较同一腕角下的肩肘力矩。',
  },
  open: {
    name: '过度开肘',
    arm: { flare: 80 },
    hint: '开肘偏好 80°。握距不变，观察肘部向肩线靠近的程度。',
  },
  tucked: {
    name: '过度夹肘',
    arm: { flare: 35 },
    hint: '开肘偏好 35°。握距不变，观察肘部向躯干靠近的程度。',
  },
  shrug: {
    name: '卧推耸肩',
    arm: { shrug: 15, up: 10 },
    hint: '推起额外上提 15°，上回旋 10°。点「推起」查看峰值，按 B 对比同一帧。',
  },
  greedy: solution(
    '肩优先（肩 → 肘 → 腕）',
    optimum.greedy,
    '与默认方案用同一组角度限制，依次优先肩、肘、腕。',
  ),
  reference: solution('肘角参考（允许更大前臂偏角）',optimum.reference,'底部肘内角 70–90°，前臂偏角上限放宽到 12°。'),
  optimal: solution('约束最优（前臂对齐）', optimum.best, '推起前 80% 的前臂偏角 ≤ 7°。'),
  custom: {
    name: '自定义方案',
    hint: '切换预设后可在这里恢复最近一次调整。导出 JSON 可另存多组。',
  },
  neutralScapula:{
    name:'固定肩胛 0°',
    arm:{retract:0,travel:0},
    hint:'双侧后缩固定为 0°，可与固定肩胛 10° 在同一帧对照。',
  },
  still: {
    name: '固定肩胛 10°',
    arm: { travel: 0 },
    hint: '后缩变化幅度 0°。拖动时间轴，对比顶端和底部的肩胛位置。',
  },
  diff: {
    name: '左侧后缩减少',
    left: { retract: -5, travel: 0 },
    hint: '左侧底部后缩 −5°，右侧 10°。比较两侧肩胛与肘部位置。',
  },
}
export function makePreset(key, custom) {
  if (key === 'custom' && custom)
    return validate({ version, parameters: custom })
  const spec = presets[key]
  const p = Object.assign(defaults(), presets.optimal.bar, spec.bar)
  for (const s of sides) Object.assign(p[s], presets.optimal.arm, spec.arm)
  Object.assign(p.l, spec.left)
  return p
}
