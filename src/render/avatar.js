import bytes from '../../assets/human-muscle-rig.glb'
import {createSkeleton,parseGLB} from '../human/skeleton.js'
import {bindPose} from './binding.js'
import {anatomy} from './anatomy.js'

// Only the display adapter needs the skin, meshes, materials and palette.
export function createAvatar(scene,style) {
  const asset = parseGLB(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length))
  const visual = createSkeleton(asset)
  const apply = bindPose(visual)
  const layers = anatomy(scene,asset,visual,style)
  return {
    layers,
    update(frame) {
      apply(frame)
      layers.animate(frame)
    }
  }
}
