import { parseGLB, createSkeleton } from '../../shared/skeleton.js'
export { parseGLB }
import { calibrate, wristConfig, maxHeight, linkage } from './wrist.js'
// SI units, +X anatomical left, +Y up, +Z feet. Joint axes live in the rig bind frame.
import { Vector3, Quaternion, Matrix4 } from 'three'
import meta from '../../../assets/human-muscle-rig.json' with { type: 'json' }
export const V = (...p) => new Vector3(...p),
  Q = () => new Quaternion(),
  rad = Math.PI / 180
const rot = (axis, deg) => Q().setFromAxisAngle(axis, deg * rad),
  world = (b) => b.getWorldPosition(V())
const delta = (a, b) => b.clone().sub(a),
  orientation = (b) => b.getWorldQuaternion(Q())
const joint = Object.fromEntries(meta.joints.map((o) => [o.name, o]))
export const sides = ['l', 'r'],
  defaults = () => ({
    follow: false,
    anchor: 19,
    grip: 66,
    touch: 14,
    stop: 0,
    l: { retract: 10, lift: 0, up: 4, flare: 55, travel: 6, palm: 15, shrug: 0 },
    r: { retract: 10, lift: 0, up: 4, flare: 55, travel: 6, palm: 15, shrug: 0 },
  })
export const ranges = {
  grip: [46, 84],
  touch: [9, 23],
  stop: [0, 15],
  retract: [-15, 20],
  lift: [-10, 18],
  up: [-8, 32],
  flare: [35, 80],
  travel: [0, 10],
  palm: [0, 90],
  shrug: [0, 16],
}
export const version = 'motionlab.bench/2'
export const legacyVersion = 'motionlab.bench/1'
export function validate(data) {
  const legacy=data?.version===legacyVersion
  if (!legacy && data?.version !== version) throw Error('文件格式不兼容')
  const out = defaults()
  // v0.7 files have a fixed touch point.
  if (!legacy) for (const key of ['follow','anchor']) {
    const v=data.parameters?.[key]
    if(v===undefined)continue
    if(key==='follow'?typeof v!=='boolean':!Number.isInteger(v)||v<0||v>90)
      throw Error('腕部联动参数无效')
    out[key]=v
  }
  for (const [key, [a, b]] of Object.entries(ranges)) {
    for (const side of key in out ? [null] : sides) {
      const src = side ? data.parameters?.[side] : data.parameters
      if(legacy && key==='palm'){
        if(src?.palm!==undefined && (!Number.isInteger(src.palm)||src.palm< -15||src.palm>25))throw Error('旧版倾角无效')
        // A world-space hand orientation cannot be converted to a constant joint angle.
        out[side].palm=15
        continue
      }
      if (['palm', 'shrug'].includes(key) && src?.[key] === undefined) continue
      const v = src?.[key]
      if (!Number.isInteger(v) || v < a || v > b)
        throw Error('参数无效 · ' + key)
      ;(side ? out[side] : out)[key] = v
    }
  }
  return out
}
export function depth(t) {
  const f = Math.min(
    1,
    Math.max(0, t < 0.46 ? t / 0.46 : t < 0.56 ? 1 : (1 - t) / 0.44),
  )
  return 0.5 - 0.5 * Math.cos(f * Math.PI)
}
// Align a segment, then align the elbow hinge using a second, non-parallel vector.
function basis(a, b) {
  const x = a.clone().normalize(),
    z = x.clone().cross(b).normalize()
  return Q().setFromRotationMatrix(
    new Matrix4().makeBasis(x, z.clone().cross(x), z),
  )
}
function align(a, b, u, v) {
  return basis(u, v).multiply(basis(a, b).invert())
}
function setWorld(b, q) {
  b.quaternion.copy(orientation(b.parent).invert().multiply(q))
}
function ease(bones, base, side) {
  for (let i = 1; i <= 2; i++) {
    const b = bones[base + '_ease' + i + '_' + side]
    if (b)
      b.quaternion
        .identity()
        .slerp(bones[base + '_' + side].quaternion, joint[b.name].ease.share)
  }
}
export function createRig(asset) {
  const {bones,root,skeleton}=createSkeleton(asset)
  root.quaternion.setFromAxisAngle(V(1, 0, 0), -Math.PI / 2)
  root.position.set(0, 0.025, 1.315096)
  const arms = []
  for (const side of sides) {
    const s = side === 'l' ? 1 : -1,
      get = (id) => bones[id + '_' + side]
    for (const [name, q] of Object.entries(meta.poses.ring_hang.rotations))
      if (/^(index|middle|ring|little|thumb)_/.test(name))
        bones[name].quaternion.fromArray(q).normalize()
    const thigh = get('thigh'),
      shin = get('shin'),
      foot = get('foot')
    const kneeDir = V(s * 0.16, -0.01, 0.39).normalize(),
      ankleDir = V(s * 0.018, -0.397, -0.043).normalize()
    setWorld(
      thigh,
      align(shin.position, V(0, 0, 1), kneeDir, V(s * 0.04, 1, 0)),
    )
    setWorld(
      shin,
      align(foot.position, V(0, 0, 1), ankleDir, V(s * 0.25, 0, 1)),
    )
    setWorld(foot, rot(V(0, 1, 0), s * 16))
    for (const n of ['thigh', 'shin']) ease(bones, n, side)
    const scap = get('scapula'),
      upper = get('upper_arm'),
      fore = get('forearm'),
      radius = get('radius'),
      hand = get('hand'),
      clav = get('clavicle')
    const lower = radius.position.clone().add(hand.position)
    const handQ = rot(V(0, 0, 1), 180 - s * 12)
    const gripOffset = V(
      ...meta.anchors['palm_' + side].offset,
    ).applyQuaternion(handQ)
    const restTip = V(s * 0.14349, 1.345919, 0.066715)
    const scapTip = restTip.clone().sub(V(...joint[scap.name].position)),
      clavTip = restTip.clone().sub(V(...joint[clav.name].position))
    arms.push({
      s,
      side,
      scap,
      clav,
      upper,
      fore,
      radius,
      hand,
      lower,
      handQ,
      gripOffset,
      calibration:calibrate(handQ,gripOffset,get('middle_01').position),
      restQ:handQ.clone(),work:{},
      scapTip,
      clavTip,
      a: fore.position.length(),
      b: lower.length(),
      hinge: V(...joint[fore.name].dof.flexion),
    })
  }
  function shoulder(a, p, k, t = 0) {
    const { scap, clav, upper, scapTip, clavTip } = a,
      axes = joint[scap.name].dof
    // Extra elevation is confined to the push. It returns to baseline at lockout.
    const raise =
      t <= 0.56 || t >= 1 ? 0 : Math.sin((Math.PI * (t - 0.56)) / 0.44) ** 2
    a.lift = Math.min(25, p.lift + (p.shrug ?? 0) * raise)
    a.retraction = p.retract - p.travel * (1 - k)
    scap.quaternion
      .copy(rot(V(...axes.protraction), -a.retraction))
      .multiply(rot(V(...axes.elevation), a.lift))
      .multiply(rot(V(...axes.upward), p.up))
    const tip = scapTip
      .clone()
      .applyQuaternion(scap.quaternion)
      .add(scap.position)
    clav.quaternion.setFromUnitVectors(
      clavTip.clone().normalize(),
      tip.sub(clav.position).normalize(),
    )
    a.S = world(upper)
  }
  // A counterfactual strategy: hold the average fore-aft location of both
  // wrist centres at the bottom. Both hands must share the same bar position.
  let previousKey='', cached
  function bottomPath(p) {
    const origin=p.touch/100
    if(!p.follow || sides.every(s=>p[s].palm===p.anchor))
      return {contact:origin,limited:false}
    const key=JSON.stringify(p)
    if(key===previousKey)return cached
    const fixed={...p,follow:false}
    const reference={...fixed,l:{...p.l,palm:p.anchor},r:{...p.r,palm:p.anchor}}
    const mean=pose=>(pose.l.W.z+pose.r.W.z)*.5
    const target=mean(solve(reference,.5,true))
    function offset(z){
      fixed.touch=z*100
      return mean(solve(fixed,.5,true))-target
    }
    let lo=origin-.04, hi=origin+.04
    const low=offset(lo),high=offset(hi)
    let limited=low>0||high<0
    if(!limited)for(let i=0;i<20;i++){
      const mid=(lo+hi)/2
      if(offset(mid)<0)lo=mid
      else hi=mid
    }
    const contact=limited?(Math.abs(low)<Math.abs(high)?lo:hi):(lo+hi)/2
    previousKey=key
    return cached={contact,limited}
  }
  function solve(p, t, geometryOnly = false) {
    const {contact,limited}=bottomPath(p)
    const k = depth(t)
    let top = Infinity
    for (const a of arms) {
      const param=p[a.side]
      if(param.palm!==a.lastExtension){
        if(!Number.isFinite(param.palm)||param.palm<0||param.palm>90)throw Error('腕背伸超出范围')
        a.wrist=wristConfig(a.calibration,param.palm)
        a.lastExtension=param.palm
      }
      shoulder(a,param,0)
      a.gripX=a.s*p.grip/200
      top=Math.min(top,a.S.y+maxHeight(a.a,a.b,a.gripX-a.wrist.dx-a.S.x,-a.S.z,a.wrist)-.001)
    }
    const z=contact*k,target=top*(1-k)+(.259+p.stop/100)*k
    let cap=Infinity
    for(const a of arms){
      shoulder(a,p[a.side],k,t)
      cap=Math.min(cap,a.S.y+maxHeight(a.a,a.b,a.gripX-a.wrist.dx-a.S.x,z-a.S.z,a.wrist)-.0001)
    }
    const y=Math.min(target,cap),result={y,z,top,k,contact,limited,clamp:target-y}
    for(const a of arms){
      const {side,s,S,fore,upper,lower,hinge,hand,handQ,wrist}=a
      const angle=p[side].flare*rad
      const kinematics=linkage(a.work,a.a,a.b,a.gripX-wrist.dx-S.x,y-S.y,z-S.z,s*Math.sin(angle),Math.cos(angle),wrist)
      if(!kinematics.valid)throw Error('当前腕角和握距无法同时满足')
      const {ex,ey,ez,wx,wy,wz,cos,sin}=kinematics
      const E=V(ex,ey,ez).add(S), W=V(wx,wy,wz).add(S), G=V(a.gripX,y,z)
      a.gripOffset.copy(G).sub(W)
      if (geometryOnly) {
        result[side] = { S, E, W, G }
        continue
      }
      const phi=Math.atan2(sin,cos)
      handQ.setFromAxisAngle(V(1,0,0),phi-wrist.theta-wrist.neutral).multiply(a.restQ)
      const u = delta(S, E),
        v = delta(E, W),
        h = u.clone().cross(v).normalize()
      setWorld(upper, align(fore.position, hinge, u, h))
      setWorld(fore, align(lower, hinge, v, h))
      // Distribute pronation through the radius without moving the wrist endpoint.
      const q = orientation(fore).invert().multiply(handQ)
      const twist = V(q.x, q.y, q.z).projectOnVector(hand.position)
      a.radius.quaternion.set(twist.x, twist.y, twist.z, q.w).normalize()
      if (a.radius.quaternion.w < 0)
        a.radius.quaternion.fromArray(
          a.radius.quaternion.toArray().map((v) => -v),
        )
      ease(bones, 'radius', side)
      setWorld(hand, handQ)
      ease(bones, 'upper_arm', side)
      ease(bones, 'forearm', side)
      result[side] = {
        S,
        E,
        W,
        G,
        retract: a.retraction,
        lift: a.lift,
        up: p[side].up,
        flex: u.angleTo(v) / rad,
        inner: 180-u.angleTo(v)/rad,

        frontTilt: Math.atan2(s*v.x,v.y)/rad,
        tilt: v.angleTo(V(0, 1, 0)) / rad,
        abduction: Math.atan2(s * u.x, u.z) / rad,
      }
    }
    if (!geometryOnly) {
      root.updateMatrixWorld(true)
      for(const side of sides){
        const arm=result[side],{E,W}=arm
        const M=arm.M=new Vector3().setFromMatrixPosition(bones['middle_01_'+side].matrixWorld)
        const angle=Math.atan2(W.z-E.z,W.y-E.y)-Math.atan2(M.z-W.z,M.y-W.y)
        arm.extension=Math.abs(angle)<1e-8?0:angle/rad
      }
    }
    return result
  }
  return { root, skeleton, bones, solve, arms }
}
