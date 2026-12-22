import { barSize,bodyDimensions } from './dimensions.js'
import { anatomy, createStage } from '../../shared/anatomy.js'
import { colors } from './moments.js'
import * as T from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { V, parseGLB, rad } from './solver.js'
import meta from '../../../assets/human-muscle-rig.json' with { type: 'json' }
import bytes from '../../../assets/human-muscle-rig.glb'
import { categories, groupFor, studyColor, highlight } from './muscles.js'
function add(group, geo, mat, x, y, z) {
  const mesh = new T.Mesh(geo, mat)
  mesh.position.set(x, y, z)
  group.add(mesh)
  return mesh
}
function standard(c, metalness = 0.18, roughness = 0.52) {
  return new T.MeshStandardMaterial({ color: c, metalness, roughness })
}
export function buildBar(bar,map) {
  const dark = standard(0x323943),
    metal = standard(0x98a3af, 0.54, 0.33),
    rubber = standard(0x191d24, 0.07),
    edge = standard(0x474e57),
    orange = standard(0xff681d),
    steel = standard(0xe1e6ed, 0.58, 0.25)
  const cylinder = (r, w, x, m) => {
    const obj = add(bar, new T.CylinderGeometry(r, r, w, 64), m, x, 0, 0)
    obj.rotation.z = Math.PI / 2
    return obj
  }
  const {length,collars,rings,shaft,sleeve,plate}=barSize
  const face=collars/2,end=length/2,disc=face+.030
  cylinder(shaft/2,collars,0,steel)
  const ringMat=standard(0xffba60,.18,.39)
  for (const s of [-1, 1]) {
    cylinder(shaft/2+.0001,face-.08,s*(face+.08)/2,metal)
    cylinder(shaft/2+.0003,.005,s*rings/2,ringMat)
    cylinder(sleeve/2,end-face,s*(end+face)/2,metal)
    cylinder(.042,.036,s*(face-.018),steel)
    cylinder(plate/2,.055,disc*s,rubber)
    cylinder(.217,.058,disc*s,dark)
    for (const dir of [-1, 1]) {
      const x = disc * s + dir * 0.03
      add(
        bar,
        new T.CircleGeometry(0.209, 64),
        new T.MeshStandardMaterial({ map }),
        x,
        0,
        0,
      ).rotation.y = (dir * Math.PI) / 2
      for (const [r, w, m] of [
        [0.214, 0.007, edge],
        [0.196, 0.002, orange],
        [0.079, 0.004, dark],
        [0.049, 0.004, edge],
      ]) {
        add(bar, new T.TorusGeometry(r, w, 8, 64), m, x, 0, 0).rotation.y =
          Math.PI / 2
      }
    }
    cylinder(0.044, 0.08, s * disc, metal)
    cylinder(0.039, 0.027, s * (disc+.054), orange)
    cylinder(0.033, 0.018, s * (disc+.077), rubber)
    cylinder(0.026, 0.012, s * (end-.008), steel)
    cylinder(0.02, 0.003, s * (end-.0015), dark)
    cylinder(0.012, 0.004, s * (end-.002), orange)
  }
}

function equipment(scene) {
  const bench = new T.Group(),
    bar = new T.Group(),
    floor = new T.Group()
  scene.add(bench, bar, floor)
  const dark = standard(0x323943),
    metal = standard(0x98a3af, 0.54, 0.33),
    rubber = standard(0x191d24, 0.07),
    edge = standard(0x474e57),
    orange = standard(0xff681d)
  const box = (w, h, d, x, y, z, m, r = 0.005) =>
    add(bench, new RoundedBoxGeometry(w, h, d, 2, r), m, x, y, z)
  box(0.299, 0.062, 1.23, 0, -0.032, 0.256, dark, 0.022)
  box(0.298, 0.006, 1.225, 0, -0.049, 0.256, orange, 0.003)
  box(0.265, 0.015, 1.178, 0, -0.07, 0.256, rubber)
  box(0.078, 0.074, 1.1, 0, -0.107, 0.256, edge)
  for (const z of [-0.198, 0.71]) {
    box(0.072, 0.193, 0.075, 0, -0.231, z, edge)
    box(0.5, 0.056, 0.075, 0, -0.341, z, dark)
    box(0.125, 0.048, 0.106, 0, -0.095, z, rubber)
    for (const s of [-1, 1]) {
      box(0.058, 0.068, 0.085, 0.237 * s, -0.341, z, rubber)
      box(0.007, 0.044, 0.064, 0.267 * s, -0.341, z, edge)
      for (const y of [-0.112, -0.335])
        add(
          bench,
          new T.CylinderGeometry(0.011, 0.011, 0.009, 6),
          metal,
          0.044 * s,
          y,
          z,
        ).rotation.z = Math.PI / 2
    }
  }
  const cv = document.createElement('canvas')
  cv.width = cv.height = 512
  const ctx = cv.getContext('2d')
  ctx.translate(256, 256)
  ctx.fillStyle = '#262b32'
  ctx.fillRect(-256, -256, 512, 512)
  for (let i = 0; i < 2; i++) {
    ctx.fillStyle = '#c0c4c8'
    ctx.textAlign = 'center'
    ctx.font = 'bold 29px Arial'
    ctx.fillText('M O T I O N', 0, -157)
    ctx.rotate(Math.PI / 2)
    ctx.font = 'bold 48px Arial'
    ctx.fillText('ML', 0, -151)
    ctx.rotate(Math.PI / 2)
  }
  const map = new T.CanvasTexture(cv)
  map.colorSpace = T.SRGBColorSpace
  map.userData.canvasTint = {r:.023,g:.028,b:.037}
  buildBar(bar,map)
  const grid = new T.GridHelper(12, 60, 0x687180, 0x505965)
  grid.position.y = -0.376
  grid.material.transparent = true
  grid.material.opacity = 0.17
  floor.add(grid)
  const tex = document.createElement('canvas')
  tex.width = tex.height = 128
  const c = tex.getContext('2d'),
    grad = c.createRadialGradient(64, 64, 2, 64, 64, 64)
  grad.addColorStop(0, 'rgba(0,0,0,.86)')
  grad.addColorStop(1, 'rgba(0,0,0,0)')
  c.fillStyle = grad
  c.fillRect(0, 0, 128, 128)
  const shadow = new T.MeshBasicMaterial({
    map: new T.CanvasTexture(tex),
    userData: {skipCanvas:true},
    transparent: true,
    depthWrite: false,
  })
  for (const [x, z, w, h] of [
    [0, 0.3, 1.2, 2.25],
    [0, 0.71, 0.98, 0.4],
    [0, -0.2, 0.98, 0.4],
    [0.27, 0.91, 0.35, 0.48],
    [-0.27, 0.91, 0.35, 0.48],
  ])
    add(floor, new T.PlaneGeometry(w, h), shadow, x, -0.375, z).rotation.x =
      -Math.PI / 2
  return { bar, bench, floor }
}
export const cameras = {
  iso: [-129, 25, 2.38, 0.204, 0.248],
  head: [180, 0, 2.65, 0.24, 0.17],
  side: [-90, 0, 1.94, 0.285, 0.23],
  above: [-90, 90, 3.65, 0.125, 0.32],
  back: [180, -90, 0.88, 0.1, 0.035],
}
export function makeView(canvas, onCamera, createModel) {
  const {scene,cam,renderer}=createStage(canvas)
  const asset = parseGLB(bytes.buffer),
    rig = createModel(asset),
    layers = anatomy(scene, asset, rig, {categories,groupFor,studyColor,highlight,
      boneTint:(base,mode)=>base==='scapula'&&mode==='bones'?'#ff762d':null}),
    gear = equipment(scene)
  // Draw the moment arm from the selected joint to the vertical load line.
  const lever = new T.Group()
  const ink = new T.MeshBasicMaterial({
    transparent: true,
    depthTest: false,
    depthWrite: false,
  })
  const anchor = add(lever, new T.SphereGeometry(0.012, 16, 12), ink, 0, 0, 0)
  const rod = add(
    lever,
    new T.CylinderGeometry(0.003, 0.003, 1, 10),
    ink,
    0,
    0,
    0,
  )
  const plumb = new T.Line(
    new T.BufferGeometry().setFromPoints([V(), V()]),
    new T.LineDashedMaterial({
      color: 0xfafafa,
      dashSize: 0.014,
      gapSize: 0.009,
      depthTest: false,
      transparent: true,
      depthWrite: false,
    }),
  )
  const arrow = new T.ArrowHelper(V(0, -1, 0), V(), 0.1, 0xffffff, 0.032, 0.021)
  lever.add(plumb, arrow)
  lever.traverse((o) => {
    o.frustumCulled = false
    o.renderOrder = 8
    if (o.material) {
      o.material.depthTest = false
      o.material.depthWrite = false
      o.material.transparent = true
    }
  })
  scene.add(lever)
  function updateLever(pose, vis) {
    lever.visible = !!vis.joint
    if (!lever.visible) return
    const arm = pose[vis.arm],
      A = arm[vis.joint],
      G = arm.G,
      B = V(G.x, A.y, G.z)
    ink.color.set(colors[vis.joint])
    anchor.position.copy(A)
    rod.position.lerpVectors(A, B, 0.5)
    rod.scale.y = A.distanceTo(B)
    rod.visible = rod.scale.y > 1e-6
    if (rod.visible)
      rod.quaternion.setFromUnitVectors(
        V(0, 1, 0),
        B.clone().sub(A).normalize(),
      )
    arrow.position.copy(G)
    arrow.visible = vis.loaded
    plumb.geometry.setFromPoints([G, B])
    plumb.computeLineDistances()
  }
  const elbowPath = new T.Group()
  let traceKey = ''
  for (let i = 0; i < 2; i++) {
    const path = new T.Line(
      new T.BufferGeometry().setFromPoints(
        Array.from({ length: 101 }, () => V()),
      ),
      new T.LineBasicMaterial({
        color: 0x52dfd4,
        depthTest: false,
        transparent: true,
        opacity: 0.88,
      }),
    )
    path.renderOrder = 4
    path.frustumCulled = false
    elbowPath.add(path)
  }
  scene.add(elbowPath)
  const trace = new T.Group()
  for (const s of [-1, 1]) {
    const path = new T.Line(
      new T.BufferGeometry().setFromPoints([V(), V()]),
      new T.LineDashedMaterial({
        color: 0xff924d,
        dashSize: 0.018,
        gapSize: 0.013,
        transparent: true,
        opacity: 0.9,
        depthTest: false,
      }),
    )
    path.renderOrder = 3
    trace.add(path)
  }
  scene.add(trace)
  const guides = document.querySelector('#alignment')
  let latest,guideOn=false,showSide='l'
  const wristGuide=document.getElementById('wristGuide')
  function wristOverlay(w,h){
    const sideView=camera[0]===-90&&camera[1]===0
    for(const part of gear.bar.children)part.visible=!sideView||Math.abs(part.position.x)<.61
    wristGuide.hidden=!(sideView&&guideOn&&latest)
    if(wristGuide.hidden)return
    const {E,W,M,extension}=latest[showSide]
    const u=P=>width*(.5+(P.z-camera[4]-offsetX)/w)
    const v=P=>height*(.5-(P.y-camera[3]-offsetY)/h)
    const xy=P=>u(P)+' '+v(P)
    const line=(id,P,Q)=>document.getElementById(id).setAttribute('d','M'+xy(P)+' L'+xy(Q))
    line('continuation',W,W.clone().addScaledVector(W.clone().sub(E),.54))
    line('forearm',E,W)
    line('handAxis',W,M)
    const joint=document.getElementById('wristMark')
    joint.setAttribute('cx',u(W))
    joint.setAttribute('cy',v(W))
    const tag=document.getElementById('wristLabel')
    tag.style.left=(u(W)+26)+'px'
    tag.style.top=(v(W)-12)+'px'
    tag.textContent=(showSide==='l'?'左':'右')+'腕背伸 '+extension.toFixed(0)+'°'
  }
  function showAlignment(w,h){
    const show=guideOn && latest && camera[0]===180 && camera[1]===0
    guides.hidden=!show
    if(!show)return
    const px=x=>width*(.5-(x+offsetX)/w)
    const py=y=>height*(.5-(y-camera[3]-offsetY)/h)
    for(const side of ['l','r']){
      const {E,W}=latest[side]
      const line=document.getElementById('plumb-'+side)
      line.setAttribute('d', 'M'+px(W.x)+' '+py(W.y)+' V'+py(E.y)+' H'+px(E.x))
      document.getElementById('actual-'+side).setAttribute('d','M'+px(W.x)+' '+py(W.y)+' L'+px(E.x)+' '+py(E.y))
    }
    const label=document.getElementById('ringScale')
    label.hidden=!gear.bar.visible
    label.style.top=(py(latest.y)+16)+'px'
    label.style.left=px(barSize.rings/2)+'px'
    label.style.width=(width*barSize.rings/w)+'px'
  }
  let camera = [...cameras.iso],
    width = 1,
    height = 1,
    offsetX = 0,
    offsetY = 0
  function render() {
    const [yaw, pitch, span, py, pz] = camera
    const aspect = width / height,
      w = span * Math.max(yaw===180 && pitch===0 ? 1 : yaw===-129 && pitch===25 ? .88 : 0.79, aspect / 1.52),
      h = w / aspect
    cam.left = -w / 2 + offsetX
    cam.right = w / 2 + offsetX
    cam.top = h / 2 + offsetY
    cam.bottom = -h / 2 + offsetY
    cam.updateProjectionMatrix()
    const a = yaw * rad,
      b = pitch * rad,
      center = V(0, py, pz)
    cam.position
      .set(Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b))
      .multiplyScalar(4)
      .add(center)
    cam.up.set(
      -Math.sin(a) * Math.sin(b),
      Math.cos(b),
      -Math.cos(a) * Math.sin(b),
    )
    cam.lookAt(center)
    gear.floor.visible = pitch > 1 && gear.bench.visible
    wristOverlay(w,h)
    renderer.render(scene, cam)
    showAlignment(w,h)
    for (const a of rig.arms) {
      const el = document.getElementById('mark-' + a.side)
      if (el.hidden || !a.S) continue
      const anchor = a.S.clone()
        .add(V(a.s * 0.036, 0, -0.068))
        .project(cam)
      el.style.transform =
        'translate(-50%,-50%) translate(' +
        Math.round((1 + anchor.x) * width * 0.5) +
        'px,' +
        Math.round(canvas.offsetTop + (1 - anchor.y) * height * 0.5) +
        'px)'
    }
  }
  const resize = () => {
    width = canvas.clientWidth
    height = canvas.clientHeight
    if (width && height) {
      renderer.setSize(width, height, false)
      render()
    }
  }
  new ResizeObserver(resize).observe(canvas)
  function setView(id) {
    camera = [...cameras[id]]
    offsetX = offsetY = 0
    render()
  }
  function zoom(ratio) {
    camera[2] = T.MathUtils.clamp(camera[2] * ratio, 0.36, 4.2)
    render()
  }
  canvas.onwheel = (e) => {
    e.preventDefault()
    zoom(Math.exp(e.deltaY * 0.001))
  }
  canvas.oncontextmenu = (e) => e.preventDefault()
  const points = new Map(),
    distance = () => {
      const [a, b] = [...points.values()]
      return Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY)
    }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId)
    points.set(e.pointerId, e)
  }
  canvas.onpointermove = (e) => {
    const prev = points.get(e.pointerId)
    if (!prev) return
    const before = points.size === 2 ? distance() : 0
    points.set(e.pointerId, e)
    if (before) {
      zoom(before / Math.max(distance(), 1))
      return
    }
    const x = e.clientX - prev.clientX,
      y = e.clientY - prev.clientY
    if (e.shiftKey || e.buttons === 2) {
      offsetX -= (x * (cam.right - cam.left)) / width
      offsetY += (y * (cam.top - cam.bottom)) / height
    } else {
      camera[0] -= x * 0.38
      camera[1] = T.MathUtils.clamp(camera[1] + y * 0.38, -90, 90)
      onCamera()
    }
    render()
  }
  canvas.onlostpointercapture =
    canvas.onpointerup =
    canvas.onpointercancel =
      (e) => points.delete(e.pointerId)
  function update(p, t, vis) {
    elbowPath.visible = vis.elbow
    if (vis.elbow && traceKey !== JSON.stringify(p)) {
      traceKey = JSON.stringify(p)
      const points = Array.from({ length: 101 }, (_, i) =>
        rig.solve(p, i / 100, true),
      )
      elbowPath.children.forEach((line, i) =>
        line.geometry.setFromPoints(points.map((q) => q[i ? 'r' : 'l'].E)),
      )
    }
    const pose = rig.solve(p, t)
    latest=pose
    showSide=vis.arm
    guideOn=vis.alignment
    layers.animate(pose, t)
    pose.indexSpan=Math.abs(rig.bones.index_02_l.matrixWorld.elements[12]-rig.bones.index_02_r.matrixWorld.elements[12])
    updateLever(pose, vis)
    gear.bench.visible = vis.bench
    gear.bar.visible = vis.bar
    trace.visible = vis.path
    gear.bar.position.set(0, pose.y, pose.z)
    if (trace.visible)
      trace.children.forEach((line, i) => {
        const x = (i ? 1 : -1) * 0.456
        line.geometry.setFromPoints([
          V(x, pose.top, 0),
          V(x, 0.259 + p.stop * 0.01, pose.contact),
        ])
        line.computeLineDistances()
      })
    render()
    return pose
  }
  return {
    dimensions:bodyDimensions(asset,rig,meta),
    gripAligned:angle=>{
      const {phase,h}=rig.arms[0].calibration
      return Math.abs(h*Math.sin(phase-angle*rad))<=barSize.shaft/2
    },
    setView,
    zoom,
    update,
    layers,
    resize,
    geometry: (p, t) => rig.solve(p, t, true),
  }
}
