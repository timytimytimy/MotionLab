import {Vector3, MathUtils} from 'three'
import {createStage} from './anatomy.js'
import {createAvatar} from './avatar.js'
import {observeStage} from './resources.js'
import {gestures} from './gestures.js'

// A pose specifies its world-space span. Horizontal framing protects the
// bar ends in wide scenes; vertical framing keeps full-body motion in view.
export function viewportSize(display,span,aspect,yaw,pitch){
  if(display.fit==='width'){
    const preset=display.cameras.find(({pose})=>pose[0]===yaw&&pose[1]===pitch)
    const width=span*Math.max(preset?.minSpan??.79,aspect/1.52)
    return {width,height:width/aspect}
  }
  const home=display.cameras?.[0]?.pose[2]??2.1
  const height=span*Math.max(1,(display.minWidth?display.minWidth/home:.65)/aspect)
  return {width:height*aspect,height}
}
export const zoomStep=.85

// A motion may supply an equipment adapter without taking over the viewport.
export function standardView(canvas,onCamera,avatarFactory=createAvatar,{display={},equipment,anatomy,overlays}={}){
  const {scene,cam,renderer}=createStage(canvas)
  const groups=display.muscles??[]
  const avatar=avatarFactory(scene,anatomy??{
    categories:groups,groupFor:base=>groups.findIndex(g=>g.meshes.includes(base))
  })
  const gear=equipment?.(scene)
  const overlay=overlays?.(scene,gear)
  const zoomBounds=display.fit==='width'?[.36,4.2]:[.12,6]
  const cameras=display.cameras??[]
  const home=cameras[0]?.pose??[50,5,2.1,.92,0]
  let [yaw,pitch,span,y,z]=home,dx=0,dy=0,w=1,h=1,latest,projectNotes
  let beforeFocus
  function focusCore(on){
    if(on&&!beforeFocus){
      beforeFocus={span,y,z,dx,dy}
      span=.86;dx=dy=0
    }else if(!on&&beforeFocus){
      ;({span,y,z,dx,dy}=beforeFocus)
      beforeFocus=null
    }
  }
  const projections=new Set()
  const project=point=>{
    const v=new Vector3().copy(point).project(cam)
    return {x:(1+v.x)*w/2,y:canvas.offsetTop+(1-v.y)*h/2}
  }
  function render(){
    const a=yaw*Math.PI/180,b=pitch*Math.PI/180
    const {width,height}=viewportSize(display,span,w/h,yaw,pitch)
    Object.assign(cam,{left:dx-width/2,right:dx+width/2,top:dy+height/2,bottom:dy-height/2})
    cam.updateProjectionMatrix()
    cam.position.set(4*Math.sin(a)*Math.cos(b),4*Math.sin(b)+y,4*Math.cos(a)*Math.cos(b)+z)
    cam.up.set(-Math.sin(a)*Math.sin(b),Math.cos(b),-Math.cos(a)*Math.sin(b))
    cam.lookAt(0,y,z)
    gear?.orient?.(cam,yaw,pitch)
    renderer.render(scene,cam)
    if(!latest)return
    overlay?.project?.(latest,project,yaw,pitch)
    for(const projectPins of projections)projectPins(latest,project,w,h)
    projectNotes?.(project,w,h,avatar.layers.anchor)
  }
  function resize(){
    w=Math.max(canvas.clientWidth,1)
    h=Math.max(canvas.clientHeight,1)
    renderer.setSize(w,h,false)
    render()
  }
  function setView(id){
    const pose=cameras.find(c=>c.id===id)?.pose??home
    ;[yaw,pitch,span,y,z]=pose
    dx=dy=0
    if(beforeFocus){
      beforeFocus={span,y,z,dx,dy}
      span=.86
      if(latest?.stack)[,y,z]=latest.joints.spine_03.world
    }
    render()
  }
  function zoom(ratio){span=MathUtils.clamp(span*ratio,...zoomBounds);render()}
  gestures(canvas,{zoom,render,
    pan(x,y){dx-=x*(cam.right-cam.left)/w;dy+=y*(cam.top-cam.bottom)/h},
    rotate(x,y){yaw-=x*.38;pitch=MathUtils.clamp(pitch+y*.38,-90,90);onCamera()}
  })
  // Redraw even if playback is paused. Keep the fitted mesh on load failure.
  avatar.ready?.then(changed=>{if(changed)render()},error=>console.warn('Portrait unavailable',error))
  const release=observeStage(canvas,resize,scene,renderer)
  return {layers:avatar.layers,focusCore,setView,resize,zoom,project,
    speak(a,s,redraw=true){if(avatar.speak?.(a,s)&&redraw)render()},
    onProjection(fn){projections.add(fn);return ()=>projections.delete(fn)},
    onNotes(fn){projectNotes=fn},
    update(frame,visible,...args){
      latest=frame
      if(beforeFocus&&frame.stack)[,y,z]=frame.joints.spine_03.world
      avatar.update(frame)
      gear?.update(frame.equipment,visible,frame)
      overlay?.update?.(frame,visible,...args)
      render()
    },
    dispose(){try{avatar.dispose?.();gear?.dispose?.()}finally{release()}}
  }
}
