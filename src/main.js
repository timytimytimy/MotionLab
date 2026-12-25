import {cheerControl} from './presentation/cheer-control.js'
import {mountTension} from './presentation/tension-panel.js'
import {proTension} from './easy/pro-tension.js'
import {mountEasy} from './easy/ui.js'
import {mountConsole} from './presentation/console.js'
import {library,parameters} from './easy/scenarios.js'
import {mountTrial} from './presentation/trial-panel.js'
import {prepareControls,addFields,metricRows} from './presentation/controls.js'
import {decode,encode,phaseIndex,stepTime,storageKey} from './core/motion.js'
const $ = (s) => document.querySelector(s),
  all = (s) => [...document.querySelectorAll(s)]
const paths = {
  help: 'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0 M9 9a3 3 0 1 1 4 2.8q-1 .4-1 2 M12 17h.01',
  upload: 'M12 15V3m-5 5 5-5 5 5M4 14v6h16v-6',
  download: 'M12 3v12m-5-5 5 5 5-5M4 14v6h16v-6',
  box: 'm12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10',
  compare: 'M12 2v20M8 5H3v14h5m8-14h5v14h-5',
  plus: 'M12 5v14M5 12h14',
  minus: 'M5 12h14',
  close: 'M6 6l12 12M6 18 18 6',
  fit: 'M3 9V4h6m6 0h6v5m0 6v5h-6m-6 0H3v-5',
  layers: 'm12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5',
  drag: 'M12 2v20M2 12h20m-13-7 3-3 3 3M9 19l3 3 3-3M5 9l-3 3 3 3M19 9l3 3-3 3',
  prev: 'M5 5v14M19 5 8 12l11 7z',
  next: 'M19 5v14M5 5l11 7-11 7z',
  mute:'M3 9h4l5-4v14l-5-4H3z M16 10l5 5m0-5-5 5',
  volume:'M3 9h4l5-4v14l-5-4H3z M15.5 9a4.5 4.5 0 0 1 0 6 M18.5 6a8.5 8.5 0 0 1 0 12',
  repeat:
    'M17 2l4 4-4 4m4-4H7a4 4 0 0 0-4 4v2m4 10-4-4 4-4m-4 4h14a4 4 0 0 0 4-4v-2',
  sliders:
    'M3 7h3m5 0h10M3 17h10m5 0h3M6 7a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0M13 17a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0',
  reset: 'M3 10a9 9 0 1 1 2 8M3 4v6h6',
  play: 'M7 4v16l13-8z',
  pause: 'M6 5h4v14H6zM14 5h4v14h-4z',
}
function icon(key) {
  const solid = ['play', 'pause', 'prev', 'next'].includes(key)
  return `<svg aria-hidden="true" viewBox="0 0 24 24" width="${solid ? 19 : 17}" height="${solid ? 19 : 17}" fill="${solid ? 'currentColor' : 'none'}" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.8"><path d="${paths[key]}"/></svg>`
}

export function start(motion,mount,{body,createView,avatarFactory,equipment,signal,switchMotion,drafts,easyStates,initialEasy=false}={}) {
  prepareControls(motion,$)
  const updateMetrics=metricRows(motion,$)
  all('[data-i]').forEach((el) =>
    el.insertAdjacentHTML('afterbegin', icon(el.dataset.i)),
  )
  const {presets,fields,initial,phases,duration}=motion
  const base=motion.makePreset(initial)
  let p=motion.makePreset(initial), t=motion.start, side='both'
  let easy,tension,pro,showEasy=false,starting=initialEasy
  let playing=false, loop=true, compare=false, view, trial
  const menu=$('#motionMenu')
  if(menu)menu.onchange=()=>switchMotion(menu.value)
  const phaseBar=$('.phases')
  let lastEnd=0
  phaseBar.style.gridTemplateColumns=phases.map(({end})=>{
    const span=end-lastEnd
    lastEnd=end
    return span+'fr'
  }).join(' ')
  for(const {name,target,end} of phases){
    const button=document.createElement('button')
    button.dataset.to=target
    button.textContent=name
    phaseBar.append(button)
    if(end<1){
      const mark=document.createElement('i')
      mark.style.left=(end*100)+'%'
      $('.marks').append(mark)
    }
  }
  function active(selector, condition) {
    for (const el of all(selector)) {
      const on = condition(el)
      el.classList.toggle('active', on)
      el.setAttribute('aria-pressed', String(on))
    }
  }
  let toastTimeout
  function toast(str) {
    $('#toast').textContent = str
    $('#toast').hidden = false
    clearTimeout(toastTimeout)
    toastTimeout = setTimeout(() => ($('#toast').hidden = true), 2300)
  }
  function slider(el, value) {
    el.value = value
    el.style.setProperty(
      '--v',
      ((value - el.min) / (el.max - el.min)) * 100 + '%',
    )
  }
  function controls(){
    syncFields(p,side,slider)
    syncConsole?.(p,side,slider)
    active('[data-side]',b=>b.dataset.side===side)
    view.sync?.(p,side)
  }
  let pendingEdit=false,syncConsole
  function draw(){
    pendingEdit=false
    if(starting)return
    const sampled=showEasy?null:trial?.read(t)
    const frame=showEasy?easy.render(t):sampled??view.render(compare?base:p,t,side)
    if(sampled)view.renderTrial(frame)
    else if(!showEasy&&frame)updateMetrics(frame)
    if(!showEasy)pro?.render(compare?base:p,sampled,t)
    const shown=frame?.replayTime??t
    slider($('#seek'),Math.round(shown*1000))
    $('#time').textContent=(sampled?.seconds??shown*duration).toFixed(2)
    const index=phaseIndex(motion,t)
    active('.phases button',el=>Number(el.dataset.to)===phases[index].target)
  }
  function comparing(v) {
    compare = v
    $('#compare').classList.toggle('active', v)
    $('#compare').innerHTML = icon('compare') + (v ? '返回编辑' : '对比默认')
    $('#compare').setAttribute('aria-pressed', String(v))
  }
  const picker = $('#preset')
  function addOptions(group, keys) {
    const parent = group ? document.createElement('optgroup') : picker
    if (group) {
      parent.label = group
      picker.append(parent)
    }
    for (const key of keys) parent.append(new Option(presets[key].name, key))
  }
  for(const group of motion.menu)addOptions(group.label,group.ids)
  const scenarios=new Map()
  for(const [label,options] of library[motion.id]??[]){
    const g=document.createElement('optgroup')
    g.label='Easy · '+label
    for(const option of options){
      const k='easy-'+option.id
      scenarios.set(k,option)
      g.append(new Option(option.name,k))
    }
    picker.append(g)
  }
  const keyName=storageKey(motion)
  let custom, notice
  for(const key of [keyName,...(motion.legacy?.storage??[])]){
    try {
      const raw=localStorage.getItem(key)
      if(!raw)continue
      const prev=decode(motion,JSON.parse(raw))
      custom=prev.parameters
      notice=prev.notice
      break
    } catch {}
  }
  function markPreset(key){
    picker.value=key
    $('#presetHint').textContent=scenarios.get(key)?.note??presets[key]?.hint??''
    if(key==='custom'){
      const copy=encode(motion,p)
      custom=copy.parameters
      try{localStorage.setItem(keyName,JSON.stringify(copy))}catch{}
    }
  }
  function replace(key,params){
    trial?.clear()
    const scene=scenarios.get(key)
    if(scene){play(false);t=scene.at??(motion.display.pull?.1:.5)}
    p=params??(scene?parameters(motion,scene):motion.makePreset(key,custom??p))
    comparing(false)
    if(key==='custom'&&!params&&notice)toast(notice)
    if(key==='custom')notice=null
    markPreset(key)
    controls()
    draw()
  }
  function edit(change,key){
    trial?.clear()
    if(compare)comparing(false)
    change(p)
    if(!playing)t=view.focus?.(key,t)??t
    notice=null
    markPreset('custom')
    controls()
    // While playing, fold all slider events into the next animation frame.
    if(playing)pendingEdit=true
    else draw()
  }
  const syncFields=addFields(fields,edit,()=>side)
  for(const el of all('[data-side]'))el.onclick=()=>{
    side=el.dataset.side
    view.onSide?.(side)
    controls()
    draw()
  }
  $('#reset').onclick=()=>{
    play(false)
    t=motion.start
    side='both'
    replace(initial)
    view.reset?.()
    controls()
    draw()
    toast('已重置动作参数')
  }
  picker.onchange=()=>replace(picker.value)
  $('#compare').onclick = () => {
    comparing(!compare)
    draw()
  }
  // A tap toggles the comparison. A long press previews only while held.
  const compareBtn=$('#compare')
  let holdTimer,preview=false,held=false
  compareBtn.onpointerdown=e=>{
    if(e.button!==0||!e.isPrimary)return
    held=false
    if(compare)return
    compareBtn.setPointerCapture(e.pointerId)
    holdTimer=setTimeout(()=>{
      play(false)
      preview=held=true
      comparing(true)
      draw()
    },260)
  }
  function endPreview(){
    clearTimeout(holdTimer)
    if(preview){preview=false;comparing(false);draw()}
  }
  compareBtn.onpointerup=compareBtn.onpointercancel=compareBtn.onlostpointercapture=endPreview
  window.addEventListener('blur',endPreview,{signal})
  compareBtn.addEventListener('click',e=>{
    if(held&&e.detail){held=false;e.stopImmediatePropagation()}
  },true)
  const cheers=cheerControl($('#cheer'),icon,(a,s)=>view?.stage?.scene.speak?.(a,s,!playing),toast,signal)
  let last, handle
  function play(value) {
    cheers.stop()
    if(value)cheers.resume()
    const paused=playing&&!value
    playing = value
    cancelAnimationFrame(handle)
    if(!playing&&(pendingEdit||paused))draw()
    if (playing) {
      if (t >= 1) t = 0
      last = performance.now()
      handle = requestAnimationFrame(tick)
    }
    $('#play').innerHTML = icon(playing ? 'pause' : 'play')
  }
  function tick(now) {
    t +=
      (Math.max(0, Math.min(0.2, (now - last) / 1000)) *
        Number($('#speed').value)) /
      (showEasy?duration:trial?.duration()??duration)
    last = now
    if (t >= 1) {
      if (loop) t %= 1
      else {
        t = 1
        play(false)
      }
      cheers.complete()
    }
    draw()
    if (playing) handle = requestAnimationFrame(tick)
  }
  function jump(to) {
    play(false)
    t = Math.max(0, Math.min(1, to))
    draw()
  }
  $('#play').onclick = () => play(!playing)
  $('#repeat').onclick = () => {
    loop = !loop
    $('#repeat').classList.toggle('active', loop)
    $('#repeat').setAttribute('aria-pressed', loop)
  }
  $('#seek').oninput = (e) => jump(Number(e.target.value) / 1000)
  for (const el of all('[data-to]'))
    el.onclick = () => jump(Number(el.dataset.to))
  $('#prev').onclick=()=>jump(showEasy?stepTime(motion,t,-1):trial?.seek(t,-1)??view.keyTime?.(t,-1)??stepTime(motion,t,-1))
  $('#next').onclick=()=>jump(showEasy?stepTime(motion,t,1):trial?.seek(t,1)??view.keyTime?.(t,1)??stepTime(motion,t,1))
  $('#about').onclick = () => {
    play(false)
    $('#guide').showModal()
  }
  $('#close').onclick = () => $('#guide').close()
  document.addEventListener('keydown', (e) => {
    if ($('dialog[open]')||e.metaKey||e.ctrlKey||e.altKey||
        e.target.matches('input:not([type=range]),textarea')||
        (e.target.matches('select')&&e.code!=='KeyB'))return
    if (e.code === 'Space' && !e.target.matches('button,a,summary')) {
      e.preventDefault()
      if (!e.repeat) play(!playing)
    }
    if (e.code === 'KeyB') {
      e.preventDefault()
      if(showEasy&&!e.repeat)easy.toggleReference()
      else if (!e.repeat && $('#compare').getClientRects().length) $('#compare').click()
    }
    if (!e.target.matches('input') && ['ArrowLeft', 'ArrowRight'].includes(e.key))
      jump((showEasy?null:trial?.seek(t,e.key==='ArrowLeft'?-1:1))??t + (e.key === 'ArrowLeft' ? -0.02/duration : 0.02/duration))
  },{signal})
  $('#load').onclick = () => $('#file').click()
  $('#file').onchange = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    try {
      if (file.size > 65536) throw Error('请选择 MotionLab 导出的 JSON')
      const data=decode(motion,JSON.parse(await file.text()))
      if(signal?.aborted)return
      view.restore?.(data.extra)
      play(false)
      side='both'
      t=data.time??t
      replace('custom',data.parameters)
      toast(data.notice??'已载入'+motion.name+'方案')
    } catch (err) {
      if(signal?.aborted)return
      toast(err instanceof SyntaxError ? '无法识别 JSON' : err.message)
    } finally {
      e.target.value = ''
    }
  }
  $('#save').onclick = () => {
    const file = new Blob(
      [
        JSON.stringify(
          encode(motion,p,t,view.extras?.()),
          null,
          2,
        ),
      ],
      { type: 'application/json' },
    )
    const a = document.createElement('a')
    a.href = URL.createObjectURL(file)
    a.download = 'MotionLab-'+motion.id+'.json'
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 2000)
  }

  // A motion owns exactly one canvas, toolbar and playback loop. Switching
  // the right panel never disposes the live scene or replaces its controls.
  function setMode(mode,first=false){
    const next=mode==='easy'
    if(next===showEasy)return
    cheers.stop()
    if(next){
      if(compare)comparing(false)
      const reference=pro.leave()
      easy??=mountEasy({motion,tension,stage:view.stage,signal,states:easyStates,
        pause:()=>play(false),jump,draw,progress:()=>t})
      showEasy=true
      const scene=easy.enter({
        reference,preset:picker.value,carry:first&&!drafts?.has(motion.id),pose:first?null:p
      })
      if(first)t=scene.time
      $('main').classList.remove('inTrial')
    }else{
      const chosen=easy.leave()
      pro.enter(easy.reference())
      showEasy=false
      if(!chosen&&trial?.duration())$('main').classList.add('inTrial')
      if(chosen){
        trial?.clear()
        p=chosen.parameters
        side='both'
        markPreset('easy-'+chosen.id)
        controls()
      }
    }
    draw()
    view.resize?.()
  }
  signal?.addEventListener('abort',()=>{
    if(view)drafts?.set(motion.id,{p:structuredClone(p),t,side,preset:picker.value,extra:motion.readExtra?.(encode(motion,p,t,view.extras?.()))})
    playing=false
    cancelAnimationFrame(handle)
    clearTimeout(holdTimer)
    clearTimeout(toastTimeout)
    view?.dispose?.()
  },{once:true})
  try{
    markPreset(initial)
    view=mount({signal,playing:()=>playing,equipment,body,createView,avatarFactory,$,all,active,motion,base,draw,jump,edit,pause:()=>play(false),toast})
    tension=mountTension({motion,jump,draw,memo:easyStates?.get(motion.id)})
    trial=mountTrial({$,motion,draw,signal,onSide:tension.setSide,onArchive:tension.clear,params:()=>p,pause:()=>{play(false);comparing(false)}})
    pro=proTension(motion,tension,trial,draw,signal,view.stage)
    if(!initialEasy)pro.enter()
    syncConsole=mountConsole(motion,edit,()=>side,$)
    const cached=drafts?.get(motion.id)
    if(cached){
      ;({p,t,side}=cached)
      markPreset(cached.preset)
      view.restore?.(cached.extra??{})
      view.onSide?.(side)
    }
    controls()
    play(false)
    draw()
    view.ready?.()
    starting=false
    if(initialEasy)setMode('easy',true)
    view.resize?.()
    $('#busy').hidden=true
    return {setMode}
  }catch(err){
    $('#busy').textContent='无法启动动作视图，请检查浏览器与动作包。'
    throw err
  }
}
