import { makeHeat } from './heat-panel.js'
import { directEdit } from './direct.js'
import { barSize } from './dimensions.js'
import { categories, studies } from './muscles.js'
import { makeAnalysis } from './analysis.js'
import { makeView } from './scene.js'
import { distance } from '../../core/frame.js'
const sides=['l','r']

export function mount({ $, all, active, base, motion, draw, jump, edit, pause, createView=makeView, avatarFactory, body }) {
  const vis={alignment:true,bench:true,bar:true,path:false,elbow:false}
  const groups=new Set([0,1,2])
  let mode='tension', cam='iso', study='retraction', previous=null
  const model=motion.createModel(body)
  const scene=createView($('canvas'),()=>active('[data-cam]',()=>false),avatarFactory)
  let pathKey,elbows
  const analysis=makeAnalysis(model,vis,base,draw,jump)
  analysis.kg=40
  const heat=makeHeat({$,draw,pause,paint,analysis,jump})
  const direct=directEdit({$,motion,model,scene,vis,pause,draw})
  const names = categories.map((c) => c.title),
    colors = categories.map((c) => c.color)
  const dot = (i) => `<i style="--dot:${colors[i]}"></i>`
  $('#studyTabs').innerHTML = Object.entries(studies)
    .map(([id, x]) => `<button data-study="${id}">${x.title}</button>`)
    .join('')
  for (const button of all('[data-study]'))
    button.onclick = () => {
      study = button.dataset.study
      mode = 'study'
      paint()
      draw()
    }
  function paint() {
    const only=heat.layers(mode==='tension')
    vis.isolate=mode==='tension'&&!!only
    $('#obj-bar').disabled=vis.isolate
    $('#obj-bar').checked=vis.bar&&!vis.isolate
    $('#obj-bar').parentElement.title=vis.isolate?'单看肌肉时临时隐藏杠铃':''
    scene.layers(mode, [...groups], mode==='tension'?only:study)
    $('#legend').hidden=mode==='tension'
    active('[data-mode]', (b) => b.dataset.mode === mode)
    active('[data-study]', (b) => mode === 'study' && b.dataset.study === study)
    $('#studyTabs').hidden = cam !== 'back' || mode==='tension'
    $('#legend').innerHTML =
      mode === 'bones'
        ? '<span><i style="--dot:#ff762d"></i>肩胛骨</span>'
        : mode === 'study'
          ? '<span>' + dot(0) + studies[study].title + ' · 示意</span>'
          : [...groups]
              .sort()
              .map((i) => `<span>${dot(i)}${names[i]}</span>`)
              .join('')
    $('#legend').classList.toggle('study', cam === 'back')
  }
  function sync(p,side) {
    direct.sync(p,side)
    active('[data-follow]',b=>(b.dataset.follow==='yes')===p.follow)
    const editSides=side==='both'?sides:[side]
    const off=editSides.some(s=>!model.gripAligned(p[s].palm))
    $('#wristNote').textContent=off?'当前角度超出自动搜索的握杠对齐范围，仅作演示。':'侧面看，0° 为手背与前臂对齐。'
    $('#wristNote').classList.toggle('off',off)
  }
  const rows = [
    ['retract', '肩胛后缩'],
    ['up', '肩胛上回旋'],
    ['lift', '肩胛上提'],
    ['abduction', '肩外展（俯视）'],
    ['inner','肘内角'],
    ['flex', '肘屈曲'],
    ['extension','腕背伸（侧面）'],
    ['tilt', '前臂偏离垂直'],
    ['frontTilt', '头侧偏角（外为正）'],
  ]
  $('#metrics').innerHTML = rows
    .map(
      ([k, title]) =>
        `<tr><td>${title}</td><td id="${k}-l"></td><td id="${k}-r"></td></tr>`,
    )
    .join('')
  const cm = x => (x*100).toFixed(1)
  function dimensions(d){
    const items=[
      ['模型身高',cm(d.height)],['肩外宽',cm(d.outer)],['肩关节中心距 · 当前','<span id="shoulderSpan"></span>'],
      ['上臂 / 前臂',cm(d.upper)+' / '+cm(d.lower)],['肩至腕 · 两段合计',cm(d.arm)],
      ['杠铃全长 / 力环间距',cm(barSize.length)+' / '+cm(barSize.rings)],
      ['两挡肩内距 / 杠铃片直径',cm(barSize.collars)+' / '+cm(barSize.plate)],
      ['掌心 / 食指间距 · 当前','<span id="handSpans"></span>']
    ]
    $('#anthropometry').innerHTML=items.map(([title,value])=>'<dt>'+title+'</dt><dd>'+value+'</dd>').join('')
  }
  function render(p,t,side) {
    for (const s of sides) {
      const mark = $('#mark-' + s)
      mark.hidden = !(mode === 'bones' || cam === 'back' || side !== 'both')
      mark.classList.toggle('selected', side === s)
    }
    analysis.prepare(p)
    if (vis.elbow && pathKey!==JSON.stringify(p)) {
      pathKey=JSON.stringify(p)
      elbows=model.elbowPath(p)
    }
    const pose = model.solve(p,t,{massKg:analysis.kg})
    if(mode==='tension')heat.update(p,pose)
    direct.frame(pose)
    scene.update(pose,vis,elbows)
    analysis.render(pose, t)
    const indexDistance=cm(pose.indexSpan)
    $('#shoulderSpan').textContent=cm(distance(pose.l.S,pose.r.S))
    $('#handSpans').textContent=cm(distance(pose.l.G,pose.r.G))+' / '+indexDistance
    $('#indexReadout').textContent='食指间距约 '+indexDistance+' cm · 力环间距 81 cm'
    for (const [key] of rows)
      for (const s of sides)
        $('#' + key + '-' + s).textContent = pose[s][key].toFixed(1) + '°'
  }
  $('#inspectBottom').onclick=()=>jump(motion.phases[1].target)
  for(const btn of all('[data-follow]'))btn.onclick=()=>edit(p=>{ p.follow=btn.dataset.follow==='yes' })
  for (const el of all('[data-mode]'))
    el.onclick = () => {
      mode = el.dataset.mode
      paint()
      draw()
    }
  for (const [i, name] of names.entries()) {
    $('#groups').insertAdjacentHTML(
      'beforeend',
      `<label>${dot(i)}${name}<input type="checkbox" id="group-${i}" ${groups.has(i) ? 'checked' : ''}></label>`,
    )
    $('#group-' + i).onchange = (e) => {
      if (e.target.checked) groups.add(i)
      else groups.delete(i)
      if (mode === 'bones' || mode === 'study' || mode==='tension') mode = 'focus'
      paint()
      draw()
    }
  }
  for (const [key, label] of Object.entries({
    bench: '卧推凳',
    bar: '杠铃',
    path: '杠铃轨迹',
    elbow: '肘部轨迹',
    alignment: '头侧与侧面对齐线',
  })) {
    $('#objects').insertAdjacentHTML(
      'beforeend',
      `<label>${label}<input type="checkbox" id="obj-${key}" ${vis[key] ? 'checked' : ''}></label>`,
    )
    $('#obj-' + key).onchange = (e) => {
      vis[key] = e.target.checked
      draw()
    }
  }
  $('#layers').onclick = () =>
    ($('#layerPanel').hidden = !$('#layerPanel').hidden)
  document.addEventListener('pointerdown', (e) => {
    if (!e.target.closest('#layerPanel,#layers')) $('#layerPanel').hidden = true
  })
  function chooseCamera(id) {
    if (id === 'back') {
      if (!previous) previous = { mode, bench: vis.bench, bar: vis.bar }
      vis.bench = false
      vis.bar = previous.bar
      if(mode!=='tension')mode = 'study'
      study = 'retraction'
    } else if (previous) {
      Object.assign(vis, { bench: previous.bench, bar: previous.bar })
      if (mode === 'study') mode = previous.mode
      previous = null
    }
    for (const k of ['bench', 'bar']) $('#obj-' + k).checked = vis[k]
    cam = id
    scene.setView(cam)
    paint()
    draw()
    active('[data-cam]', (b) => b.dataset.cam === cam)
  }
  for (const el of all('[data-cam]'))
    el.onclick = () => chooseCamera(el.dataset.cam)
  $('#plus').onclick = () => scene.zoom(0.82)
  $('#minus').onclick = () => scene.zoom(1 / 0.82)
  $('#fit').onclick = () => {
    scene.setView(cam)
    active('[data-cam]', (b) => b.dataset.cam === cam)
  }
  dimensions(model.dimensions)
  paint()
  return {
    sync,render,resize:scene.resize,
    onSide(side){if(side!=='both')vis.arm=side},
    focus(key,t){if(key==='shrug'&&(t<=.56||t>=.98))return .78},
    reset(){direct.close();vis.arm='l';vis.joint=null;analysis.kg=40;heat.defaults();mode='tension';chooseCamera('iso')},
    extras:()=>({massKg:analysis.kg,...heat.settings()}),
    restore(extra){analysis.kg=extra.massKg;heat.restore(extra);vis.arm='l'},
  }
}
