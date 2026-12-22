import {
  sampleCycle,
  armLength,
  moments,
  handForce,
  colors,
  joints,
  jointNames,
  readMass,
} from './moments.js'
const $ = (s) => document.querySelector(s)
const fmt = (n) => n.toFixed(1)
export function makeAnalysis(scene, vis, base, draw, jump) {
  let kg = 100,
    initial = sampleCycle(scene.geometry, base),
    cycle,
    key = '',
    bottom, reference, settings,
    graphKey = ''
  vis.arm = 'l'
  vis.joint = null
  const curves = $('#curves'),
    chart = $('#chart')
  const elements = {}
  for (const k of joints) {
    const color = colors[k],
      name = jointNames[k]
    $('#moments').insertAdjacentHTML(
      'beforeend',
      `<tr style="--ink:${color}">
     <td><button id="joint-${k}" title="在模型上显示或隐藏${name}关节力臂"><i></i>${name}</button></td>
     <td id="moment-${k}"></td><td><button id="peak-${k}" title="跳转到${name}关节首次峰值"></button></td><td id="diff-${k}"></td></tr>`,
    )
    curves.insertAdjacentHTML(
      'beforeend',
      `<polyline id="curve-${k}" stroke="${color}" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round" fill="none"/>`,
    )
    chart.insertAdjacentHTML(
      'beforeend',
      `<i id="pin-${k}" style="background:${color}"></i>`,
    )
    const row = (elements[k] = Object.fromEntries(
      ['joint', 'moment', 'peak', 'diff', 'curve', 'pin'].map((field) => [
        field,
        $('#' + field + '-' + k),
      ]),
    ))
    row.joint.onclick = () => {
      vis.joint = vis.joint === k ? null : k
      draw()
    }
    row.peak.onclick = () => jump(kg ? cycle[vis.arm][k].time : 0)
  }
  function mass(value) {
    kg = readMass(value)
    $('#kg').value = kg
    draw()
  }
  $('#kg').onchange = (e) => {
    const v = e.target.valueAsNumber
    if (!Number.isFinite(v) || v < 0 || v > 500 || !Number.isInteger(v * 10)) {
      e.target.value = kg
      e.target.setCustomValidity('请输入 0 到 500，最多一位小数')
      e.target.reportValidity()
      e.target.setCustomValidity('')
      return
    }
    mass(v)
  }
  $('#kg').onkeydown = (e) => {
    if (e.key === 'Enter') e.target.blur()
  }
  $('#heavier').onclick = () =>
    mass(Math.min(500, Math.round(kg * 10 + 25) / 10))
  $('#lighter').onclick = () => mass(Math.max(0, Math.round(kg * 10 - 25) / 10))
  for (const el of document.querySelectorAll('[data-arm]'))
    el.onclick = () => {
      vis.arm = el.dataset.arm
      draw()
    }
  $('#info').onclick = () => $('#formula').showModal()
  $('#closeFormula').onclick = () => $('#formula').close()
  $('#fold').onclick = () => {
    const panel = $('#forceBody')
    panel.hidden = !panel.hidden
    $('#fold').setAttribute('aria-expanded', String(!panel.hidden))
    if (panel.hidden) vis.joint = null
    draw()
  }
  function scrub(e) {
    const r = chart.getBoundingClientRect()
    jump((e.clientX - r.left) / r.width)
  }
  chart.onpointerdown = (e) => {
    chart.setPointerCapture(e.pointerId)
    scrub(e)
  }
  chart.onpointermove = (e) => {
    if (chart.hasPointerCapture(e.pointerId)) scrub(e)
  }

  function prepare(p) {
    vis.loaded = kg > 0
    const now = JSON.stringify(p)
    if (key !== now) {
      cycle =
        now === JSON.stringify(base) ? initial : sampleCycle(scene.geometry, p)
      settings={anchor:p.anchor,follow:p.follow,touch:p.touch}
      bottom=scene.geometry(p,.5)
      reference=scene.geometry({...p,follow:false,
        l:{...p.l,palm:p.anchor},r:{...p.r,palm:p.anchor}},.5)
      key = now
    }
  }
  let scale = 1
  function render(pose, t) {
    const s = vis.arm,
      rows = cycle[s],
      arm = pose[s],
      current = moments(arm, kg)
    const next = key + s + kg
    if (next !== graphKey) {
      graphKey = next
      for (const el of document.querySelectorAll('[data-arm]')) {
        el.classList.toggle('active', s === el.dataset.arm)
        el.setAttribute('aria-pressed', String(s === el.dataset.arm))
      }
      const arm0=bottom[s],u=arm0.E.clone().sub(arm0.S),v=arm0.W.clone().sub(arm0.E)
      const abd=Math.atan2(Math.abs(u.x),u.z)*180/Math.PI
      const inner=180-u.angleTo(v)*180/Math.PI
      const actual=moments(arm0,kg),control=moments(reference[s],kg)
      $('#actualTouch').textContent='落点 '+settings.touch+' → '+fmt(bottom.contact*100)+' cm'
      $('#pathNote').textContent=settings.follow?'尽量保持双腕中点在头脚方向的位置。':'锁定落点，允许腕心前后移动。'
      $('#bottomAngles').textContent=(s==='l'?'左':'右')+'侧底部 · 肩外展 '+fmt(abd)+'° / 肘内角 '+fmt(inner)+'°'
      $('#wristBase').textContent='较双腕 '+settings.anchor+'° 的底部外力矩变化（N·m）'
      for(const k of joints){
        const d=actual[k]-control[k]
        $('#d'+k.toLowerCase()).textContent=jointNames[k]+' '+(Math.abs(d)<.05?'0.0':(d>0?'+':'')+fmt(d))
      }
      $('#limitMsg').hidden=!bottom.limited
      const sum = (data) => joints.reduce((n, k) => n + data[k].peak, 0) * kg
      const total = sum(rows),
        change = total - sum(initial[s])
      $('#sumSide').textContent = s === 'l' ? '左侧' : '右侧'
      $('#peakSum').textContent = fmt(total)
      $('#sumDelta').textContent =
        '较默认 ' +
        (Math.abs(change) < 0.05
          ? '0.0'
          : (change > 0 ? '+' : '') + fmt(change))
      $('#sumDelta').className =
        Math.abs(change) < 0.05 ? '' : change > 0 ? 'higher' : 'lower'
      const max = Math.max(...joints.map((k) => rows[k].peak)) * kg
      const step = max < 10 ? 1 : max < 100 ? 10 : 25
      scale = Math.max(1, Math.ceil((max * 1.04) / step) * step)
      $('#ceiling').textContent = scale
      for (const k of joints) {
        const r = rows[k],
          el = elements[k]
        el.curve.setAttribute(
          'points',
          r.values
            .map((v, i) =>
              [
                (600 * i) / (r.values.length - 1),
                (100 - (100 * v * kg) / scale).toFixed(3),
              ].join(','),
            )
            .join(' '),
        )
        el.peak.textContent = fmt(kg * r.peak)
        const delta = (r.peak - initial[s][k].peak) * kg
        el.diff.textContent =
          Math.abs(delta) < 0.05 ? '0.0' : (delta > 0 ? '+' : '') + fmt(delta)
      }
    }
    $('#cursor').setAttribute('x1', 600 * t)
    $('#cursor').setAttribute('x2', 600 * t)
    for (const k of joints) {
      const el = elements[k]
      el.pin.style.left = t * 100 + '%'
      el.pin.style.top = 100 - (100 * current[k]) / scale + '%'
      el.moment.textContent = fmt(current[k])
      el.joint.setAttribute('aria-pressed', String(vis.joint === k))
    }
    $('#assumption').textContent = vis.joint
      ? jointNames[vis.joint] +
        '力臂 ' +
        fmt(100 * armLength(arm[vis.joint], arm.G)) +
        ' cm'
      : '每手 ' + fmt(handForce(kg)) + ' N · 均分'
  }
  return {
    prepare,
    render,
    get kg() {
      return kg
    },
    set kg(v) {
      kg = readMass(v)
      $('#kg').value = kg
    },
  }
}
