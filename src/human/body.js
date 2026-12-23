import profile from '../../assets/body.json' with {type:'json'}
import {skinNodes} from './skeleton.js'
import {Vector3} from 'three'

// SI metres. Segment lengths are derived from the same bind offsets used for IK.
export function bodyProfile(source = profile) {
  // Legacy v0.9 callers pass the original parsed GLB.
  const data = source.gltf ? {...profile,nodes:skinNodes(source)} : source
  const lookup = Object.fromEntries(data.nodes.map(n=>[n.name,n.translation]))
  const offset = name => new Vector3(...lookup[name])
  const upper = offset('forearm_l').length()
  const lower = offset('radius_l').add(offset('hand_l')).length()
  // Paired AC landmarks in the human-muscle-rig bind frame (metres).
  const landmarks=data.landmarks??{ac:{l:[.14349,1.345919,.066715],r:[-.14349,1.345919,.066715]}}
  return {...data,landmarks,dimensions:{
    ...data.surface,upper,lower,arm:upper+lower,
    thigh:offset('shin_l').length(),shin:offset('foot_l').length(),
  }}
}
