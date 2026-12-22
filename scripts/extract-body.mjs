// Preserve exact GLB offsets rather than the rounded positions in the metadata.
import {readFileSync,writeFileSync} from 'node:fs'
import meta from '../assets/human-muscle-rig.json' with {type:'json'}
import {parseGLB,skinNodes} from '../src/shared/skeleton.js'
import {measureSurface} from '../src/shared/measure.js'
const bytes = readFileSync(new URL('../assets/human-muscle-rig.glb',import.meta.url))
const asset = parseGLB(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length))
const data = {
  id:meta.name+'@'+meta.version, attribution:meta.attribution,
  surface:measureSurface(asset,meta), nodes:skinNodes(asset),
  axes:Object.fromEntries(meta.joints.map(({name,position,dof,ease})=>[name,{position,dof,ease}])),
  palms:{l:meta.anchors.palm_l.offset,r:meta.anchors.palm_r.offset},
  fingers:Object.fromEntries(Object.entries(meta.poses.ring_hang.rotations)
    .filter(([key])=>/^(index|middle|ring|little|thumb)_/.test(key))),
}
writeFileSync(new URL('../assets/body.json',import.meta.url), JSON.stringify(data,null,2)+'\n')
