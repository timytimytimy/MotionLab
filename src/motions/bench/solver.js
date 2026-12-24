import {bend} from '../../kinematics/two-link.js'
import {physics} from '../../biomechanics/human/physical.js'
import { parseGLB, createSkeleton } from '../../human/skeleton.js'
export { parseGLB }
import { calibrate, wristConfig, maxHeight, linkage } from './wrist.js'
// SI units, +X anatomical left, +Y up, +Z feet. Joint axes live in the rig bind frame.
import { Vector3, Quaternion, Matrix4 } from 'three'
import {createShoulder} from '../../human/shoulder.js'
import {bodyProfile} from '../../human/body.js'
export const V = (...p) => new Vector3(...p),
  Q = () => new Quaternion(),
  rad = Math.PI / 180
const rot = (axis, deg) => Q().setFromAxisAngle(axis, deg * rad)
const delta = (a, b) => b.clone().sub(a),
  orientation = (b) => b.getWorldQuaternion(Q())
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
import {readEffort} from './effort.js'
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
  if(data.parameters?.offsetM!==undefined){
    const x=data.parameters.offsetM
    if(!Number.isFinite(x)||Math.abs(x)>out.grip/200)throw Error('偏载超出握距')
    out.offsetM=x
  }
  if(data.parameters?.effort!==undefined)out.effort=readEffort(data.parameters.effort)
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
function ease(joint, bones, base, side) {
  for (let i = 1; i <= 2; i++) {
    const b = bones[base + '_ease' + i + '_' + side]
    if (b)
      b.quaternion
        .identity()
        .slerp(bones[base + '_' + side].quaternion, joint[b.name].ease.share)
  }
}
export function createRig(source) {
  const body = bodyProfile(source)
  const joint = body.axes
  const {bones,root,skeleton}=createSkeleton(body)
  root.quaternion.setFromAxisAngle(V(1, 0, 0), -Math.PI / 2)
  root.position.set(0, 0.025, 1.315096)
  // Keep the GH line at the same station on the bench as proportions
  // change. Bar coordinates and the bench remain fixed in world space.
  if(body.personal){
    const ref=bodyProfile()
    root.position.z+=body.axes.upper_arm_l.position[1]-ref.axes.upper_arm_l.position[1]
  }
  const arms = []
  for (const side of sides) {
    const s = side === 'l' ? 1 : -1,
      get = (id) => bones[id + '_' + side]
    for (const [name, q] of Object.entries(body.fingers))
      if (/^(index|middle|ring|little|thumb)_/.test(name))
        bones[name].quaternion.fromArray(q).normalize()
    const thigh = get('thigh'),
      shin = get('shin'),
      foot = get('foot')
    const kneeDir = V(s * 0.16, -0.01, 0.39).normalize(),
      ankleDir = V(s * 0.018, -0.397, -0.043).normalize()
    // Keep the requested horizontal stance. Reconstruct the knee with
    // immutable link lengths and the actual support plane of the equipment.
    const H=thigh.getWorldPosition(V()),a=shin.position.length(),b=foot.position.length()
    const pole=H.clone().addScaledVector(kneeDir,a)
    const A=pole.clone().addScaledVector(ankleDir,b)
    A.y=physics.padY-physics.padHeight+physics.ankle*(body.surface.footScale??1)
    const K=bend(H,A,a,b,pole)
    kneeDir.subVectors(K,H).normalize()
    ankleDir.subVectors(A,K).normalize()
    setWorld(
      thigh,
      align(shin.position, V(0, 0, 1), kneeDir, V(s * 0.04, 1, 0)),
    )
    setWorld(
      shin,
      align(foot.position, V(0, 0, 1), ankleDir, V(s * 0.25, 0, 1)),
    )
    setWorld(foot, rot(V(0, 1, 0), s * 16))
    for (const n of ['thigh', 'shin']) ease(joint, bones, n, side)
    const upper = get('upper_arm'),
      fore = get('forearm'),
      radius = get('radius'),
      hand = get('hand')
    const lower = radius.position.clone().add(hand.position)
    const handQ = rot(V(0, 0, 1), 180 - s * 12)
    const gripOffset = V(
      ...body.palms[side],
    ).applyQuaternion(handQ)
    arms.push({
      s,
      side,
      girdle:createShoulder({side,bones,body}),
      upper,
      fore,
      radius,
      hand,
      lower,
      handQ,
      gripOffset,
      calibration:calibrate(handQ,gripOffset,get('middle_01').position),
      restQ:handQ.clone(),work:{},
      a: fore.position.length(),
      b: lower.length(),
      hinge: V(...joint[fore.name].dof.flexion),
    })
  }
  function shoulder(a, p, k, t = 0) {
    // Extra elevation is confined to the push. It returns to baseline at lockout.
    const raise =
      t <= 0.56 || t >= 1 ? 0 : Math.sin((Math.PI * (t - 0.56)) / 0.44) ** 2
    a.lift = Math.min(25, p.lift + (p.shrug ?? 0) * raise)
    a.retraction = p.retract - p.travel * (1 - k)
    a.target=a.girdle.target({retract:a.retraction,lift:a.lift,up:p.up})
    a.S=a.target.world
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
    const k = p.response ? 1 : depth(t)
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
    const roll=p.response?.roll??0
    const z=contact*k,target=p.response?.height??top*(1-k)+(.259+p.stop/100)*k
    let cap=Infinity
    for(const a of arms){
      shoulder(a,p[a.side],k,t)
      if(p.response)a.gripX*=Math.cos(roll)
      cap=Math.min(cap,a.S.y+maxHeight(a.a,a.b,a.gripX-a.wrist.dx-a.S.x,z-a.S.z,a.wrist)-.0001-a.s*p.grip/200*Math.sin(roll))
    }
    const y=Math.min(target,cap),result={y,z,top,k,contact,limited,clamp:target-y}
    for(const a of arms){
      const {side,s,S,fore,upper,lower,hinge,hand,handQ,wrist}=a
      const angle=p[side].flare*rad
      const handY=y+s*p.grip/200*Math.sin(roll)
      const kinematics=linkage(a.work,a.a,a.b,a.gripX-wrist.dx-S.x,handY-S.y,z-S.z,s*Math.sin(angle),Math.cos(angle),wrist)
      if(!kinematics.valid)throw Error('当前腕角和握距无法同时满足')
      const {ex,ey,ez,wx,wy,wz,cos,sin}=kinematics
      const E=V(ex,ey,ez).add(S), W=V(wx,wy,wz).add(S), G=V(a.gripX,handY,z)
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
      // Travel=0 pins the shoulder strategy. Otherwise allow a small,
      // bounded arm-direction preference within the AC closure manifold.
      const tracking=.08*Math.min(1,p[side].travel/6)
      const girdle=a.girdle.solve(a.target,E,tracking)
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
      ease(joint, bones, 'radius', side)
      setWorld(hand, handQ)
      ease(joint, bones, 'upper_arm', side)
      ease(joint, bones, 'forearm', side)
      result[side] = {
        S,
        E,
        W,
        G,
        girdle,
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
  return { root, skeleton, bones, solve, arms, body }
}
