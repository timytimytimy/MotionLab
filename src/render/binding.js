// Bind once to a second, independent visual skeleton. Compatible hierarchies only.
// A target with a different rest pose needs its own retargeter.
export function bindPose(target, names = {}) {
  const pairs = Object.entries(target.bones).map(([name,bone])=>[names[name] ?? name,bone])
  return frame => {
    if(frame.schema!=='motionlab.frame/1') throw Error('姿态版本不兼容')
    for(const [id,bone] of pairs){
      const transform=frame.joints[id]
      if(!transform) throw Error('缺少骨骼 '+id)
      const parent = bone === target.root ? null : (names[bone.parent.name] ?? bone.parent.name)
      if (transform.parent!==parent) throw Error('骨架层级不兼容 '+id)
      bone.position.fromArray(transform.position)
      bone.quaternion.fromArray(transform.rotation)
    }
    target.root.updateMatrixWorld(true)
  }
}
