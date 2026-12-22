// SI units. Grip anchors and proximal interphalangeal joints are separate measurements.
export const barSize = Object.freeze({length:2.2, collars:1.32, shaft:.029, sleeve:.05, rings:.81, plate:.45})

// Compatibility for v0.9 scripts measuring a specific asset.
import {measureSurface} from '../../shared/measure.js'
export function bodyDimensions(asset,rig,meta) {
  const {a,b}=rig.arms[0]
  return {...measureSurface(asset,meta),upper:a,lower:b,arm:a+b}
}
