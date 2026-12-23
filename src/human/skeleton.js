import { Bone, Skeleton } from 'three'

export function parseGLB(buffer) {
  const len = new DataView(buffer).getUint32(12, true)
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, len)))
  return { gltf, offset: 28 + len, buffer }
}

// JOINTS_0 indexes the skin's ordered joint list, not the node array.
export function skinNodes({gltf}) {
  const skin = gltf.skins[gltf.nodes.find(n => n.mesh === 0 && n.skin != null)?.skin ?? 0]
  const ids = new Set(skin.joints)
  const parents = new Map()
  for (const id of ids) {
    const n = gltf.nodes[id]
    if (n.matrix || n.rotation || n.scale) throw Error('默认骨架适配器仅支持平移绑定姿态')
    for (const child of n.children ?? []) if (ids.has(child)) parents.set(child, n.name)
  }
  return skin.joints.map(id => ({
    name:gltf.nodes[id].name, parent:parents.get(id) ?? null,
    translation:gltf.nodes[id].translation ?? [0,0,0],
  }))
}

export function createSkeleton(source) {
  const nodes = source.gltf ? skinNodes(source) : source.nodes
  const bones = Object.create(null)
  const list = nodes.map(n => {
    if (!n.name || bones[n.name]) throw Error('无效骨骼名称')
    const b = bones[n.name] = new Bone()
    b.name = n.name
    b.position.fromArray(n.translation)
    return b
  })
  let root
  for (const {name,parent} of nodes) {
    if (parent) {
      if (!bones[parent]) throw Error('缺少父骨骼 '+parent)
      bones[parent].add(bones[name])
    } else {
      if (root) throw Error('需要单根骨架')
      root = bones[name]
    }
  }
  if (!root || nodes.some(n => !root.getObjectByName(n.name))) throw Error('骨架层级不连通')
  root.updateMatrixWorld(true)
  return {bones,root,skeleton:new Skeleton(list)}
}
