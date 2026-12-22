// MotionFrame v1. Right-handed metres, +X left, +Y up, +Z feet.
// Local transforms are absolute (root in world space), quaternion order XYZW.
export function captureFrame(rig, motionId, t) {
  const joints = {}
  for (const [name,bone] of Object.entries(rig.bones)) {
    const m = bone.matrixWorld.elements
    joints[name] = {
      parent:bone.parent?.name || null,
      position:bone.position.toArray(),
      rotation:bone.quaternion.toArray(),
      world:[m[12],m[13],m[14]],
    }
  }
  return {schema:'motionlab.frame/1',motionId,bodyId:rig.body.id,t,joints,
    equipment:{},moments:{},highlights:{}}
}

export function distance(a,b) {
  return Math.hypot(a.x-b.x,a.y-b.y,a.z-b.z)
}
