import {speechRig} from './speech.js'
import bytes from '../../assets/human-muscle-rig.glb'
import {createSkeleton,parseGLB} from '../human/skeleton.js'
import {bindPose} from './binding.js'
import {anatomy} from './anatomy.js'

import portrait from '../../assets/MotionLab-Portrait-V2.glb'
import {loadPortrait,applyPortrait} from './portrait.js'

let portraitData
// Only the display adapter needs the skin, meshes, materials and palette.
export function createAvatar(scene,style,decodeJPEG) {
  const asset = parseGLB(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length))
  const visual = createSkeleton(asset)
  const apply = bindPose(visual)
  const layers = anatomy(scene,asset,visual,style)
  const head=visual.bones.head?.getObjectByName('mannequin-head')
  let closed=false,articulate
  async function showPortrait(){
    if(!head)return false
    portraitData??=loadPortrait(portrait,decodeJPEG).catch(error=>{
      portraitData=null
      throw error
    })
    const data=await portraitData
    if(closed)return false
    applyPortrait(head,data)
    articulate=speechRig(head)
    return true
  }
  return {
    ready:showPortrait(),
    speak:(a,s)=>articulate?.(a,s),
    dispose(){closed=true},
    layers,
    update(frame) {
      apply(frame)
      layers.animate(frame)
    }
  }
}
