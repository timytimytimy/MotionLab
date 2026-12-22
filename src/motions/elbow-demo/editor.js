import bytes from '../../../assets/human-muscle-rig.glb'
import {parseGLB} from '../../shared/skeleton.js'
import {createStage,anatomy} from '../../shared/anatomy.js'

export function mount({$,motion}){
  const canvas=$('canvas')
  const asset=parseGLB(bytes.buffer)
  const model=motion.createModel(asset)
  const {scene,cam,renderer}=createStage(canvas)
  const layers=anatomy(scene,asset,model)
  layers('bones',[])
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
    resize,
    render(p,t){
      const pose=model.solve(p,t)
      $('#angleNow').textContent=pose.angle.toFixed(1)+'°'
      renderer.render(scene,cam)
    }
  }
}
