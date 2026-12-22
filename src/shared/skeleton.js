import { Bone, Skeleton } from 'three'

// The first 76 nodes of human-muscle-rig v1 are its bind skeleton.
export function parseGLB(buffer) {
  const len = new DataView(buffer).getUint32(12, true)
  const gltf = JSON.parse(
    new TextDecoder().decode(new Uint8Array(buffer, 20, len)),
  )
  return { gltf, offset: 28 + len, buffer }
}
export function createSkeleton(asset) {
  const nodes = asset.gltf.nodes.slice(0, 76),
    bones = {},
    list = nodes.map((n) => {
      const b = (bones[n.name] = new Bone())
      b.name = n.name
      b.position.fromArray(n.translation)
      return b
    })
  nodes.forEach((n, i) => n.children?.forEach((k) => list[i].add(list[k])))
  const root = bones.root
  root.updateMatrixWorld(true)
  const skeleton = new Skeleton(list)
  return {bones,root,skeleton}
}
