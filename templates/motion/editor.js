import {createAvatar} from '../../shared/avatar.js'
import {createStage} from '../../shared/anatomy.js'

export function mount({$,motion,body,avatarFactory,createView=makeView}){
  const model=motion.createModel(body)
  const view=createView($('canvas'),()=>{},avatarFactory)
  view.layers('bones',[])
  return {
    resize:view.resize,
    render(p,t){
      const pose=model.solve(p,t)
      $('#angleNow').textContent=pose.angle.toFixed(1)+'°'
      view.update(pose)
    }
  }
}

function makeView(canvas,onCamera,avatarFactory=createAvatar){
  const {scene,cam,renderer}=createStage(canvas)
  const avatar=avatarFactory(scene)
  cam.position.set(2.8,1.1,1.65)
  cam.lookAt(0,.90,.12)
  function resize(){
    const w=Math.max(canvas.clientWidth,1),h=Math.max(canvas.clientHeight,1)
    const half=Math.max(1.01,.62*h/w)
    Object.assign(cam,{left:-half*w/h,right:half*w/h,top:half,bottom:-half})
    cam.updateProjectionMatrix()
    renderer.setSize(w,h,false)
    renderer.render(scene,cam)
  }
  new ResizeObserver(resize).observe(canvas)
  return {
    layers:avatar.layers,resize,
    update(frame){
      avatar.update(frame)
      renderer.render(scene,cam)
    }
  }
}
