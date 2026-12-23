import {gestures} from '../../render/gestures.js'
import {observeStage} from '../../render/resources.js'
import {display} from './display.js'
import { barSize } from './dimensions.js'
import { createStage } from '../../render/anatomy.js'
import { colors } from './moments.js'
import * as T from 'three'
import {add,createEquipment} from './equipment.js'
export {buildBar} from './equipment.js'
import {createAvatar} from '../../render/avatar.js'
import { categories, groupFor, studyColor } from './muscles.js'
const V=(...xyz)=>new T.Vector3(...xyz),rad=Math.PI/180
export const cameras=Object.fromEntries(display.cameras.map(c=>[c.id,c.pose]))
export function makeView(canvas, onCamera, avatarFactory=createAvatar,{equipment=createEquipment}={}) {
  const {scene,cam,renderer}=createStage(canvas)
  const avatar = avatarFactory(scene, {categories,groupFor,studyColor,
      boneTint:(base,mode)=>mode==='bones'?({scapula:'#ff762d',clavicle:'#29cec1'}[base]??null):null}),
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
      dir=V(...pose.simulation.chains[vis.arm].contacts[0].forceN).normalize(),
      B=G.clone().addScaledVector(dir,A.clone().sub(G).dot(dir))
    arrow.setDirection(dir)
    ink.color.set(colors[vis.joint])
    anchor.position.copy(A)
    rod.position.lerpVectors(A, B, 0.5)
    rod.scale.y = B.distanceTo(A)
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
  let lastPath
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
    line('continuation',W,V().copy(W).addScaledVector(V().copy(W).sub(E),.54))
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
  let projectPins,projectNotes
  function project(point) {
    const a=V().copy(point).project(cam)
    return {x:(1+a.x)*width/2, y:canvas.offsetTop+(1-a.y)*height/2}
  }
  function render() {
    const [yaw, pitch, span, py, pz] = camera
    const aspect = width / height,
      w = span * Math.max(yaw===180 && pitch===0 ? 1 : yaw===cameras.iso[0] && pitch===cameras.iso[1] ? 1.06 : 0.79, aspect / 1.52),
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
    if (!latest) return
    projectPins?.(latest,project,width,height)
    projectNotes?.(project,width,height,avatar.layers.anchor)
    for (const side of ['l','r']) {
      const el = document.getElementById('mark-' + side)
      if (el.hidden) continue
      const anchor = V().copy(latest[side].S)
        .add(V((side==='l'?1:-1) * 0.036, 0, -0.068))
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
  const dispose=observeStage(canvas,resize,scene,renderer)
  function setView(id) {
    camera = [...cameras[id]]
    offsetX = offsetY = 0
    render()
  }
  function zoom(ratio) {
    camera[2] = T.MathUtils.clamp(camera[2] * ratio, 0.36, 4.2)
    render()
  }
  gestures(canvas,{zoom,render,
    pan(x,y){
      offsetX-=x*(cam.right-cam.left)/width
      offsetY+=y*(cam.top-cam.bottom)/height
    },
    rotate(x,y){
      camera[0]-=x*.38
      camera[1]=T.MathUtils.clamp(camera[1]+y*.38,-90,90)
      onCamera()
    }
  })
  function update(pose,vis,elbows) {
    elbowPath.visible = vis.elbow
    if (vis.elbow && lastPath !== elbows) {
      lastPath = elbows
      elbowPath.children.forEach((line,i) =>
        line.geometry.setFromPoints(elbows.map(pair=>pair[i])))
    }
    latest=pose
    showSide=vis.arm
    guideOn=vis.alignment&&!vis.isolate
    avatar.update(pose)
    const bar=pose.equipment.bar
    updateLever(pose, vis)
    gear.update(pose.equipment,vis)
    trace.visible = vis.path
    if (trace.visible)
      trace.children.forEach((line, i) => {
        const x = (i ? 1 : -1) * 0.456
        line.geometry.setFromPoints([
          V(x, pose.top, 0),
          V(x, bar.bottomY, pose.contact),
        ])
        line.computeLineDistances()
      })
    render()
  }
  return {dispose,setView,zoom,update,layers:avatar.layers,resize,project,onProjection(fn){projectPins=fn},onNotes(fn){projectNotes=fn}}
}
