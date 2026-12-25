// SI units. Grip anchors and proximal interphalangeal joints are separate measurements.
export {barSize} from '../../biomechanics/barbell.js'

// Compatibility for v0.9 scripts measuring a specific asset.
import {measureSurface} from '../../human/measure.js'
export function bodyDimensions(asset,rig,meta) {
  const {a,b}=rig.arms[0]
  return {...measureSurface(asset,meta),upper:a,lower:b,arm:a+b}
}
