import bench from '../../src/motions/bench/index.js'
import {depth} from '../../src/motions/bench/solver.js'

// Caps apply to the same requested trajectory. At a given depth, lowering and
// raising are identical in this quasi-static experiment, so solve each once.
const model = bench.createModel()
const frames = []
for (const cap of [0, 3, 10]) {
  for (const phase of [0.51, 0.62, 0.66, 0.72, 0.78, 0.82, 0.86, 0.90]) {
    const requested = 10 * depth(phase)
    const retract = Math.min(cap, requested)
    const side = {retract, travel:0, lift:0, up:4, flare:75, palm:19, shrug:0}
    const params = {grip:76, touch:9, stop:0, follow:true, anchor:19, l:{...side}, r:{...side}}
    const {S,E,W,G} = model.solve(params, phase, {massKg:16}).r
    const points = [S,E,W,G].map(({x,y,z}) => [y,-z,-x])
    frames.push({cap, phase, requested, retract, points})
  }
}
console.log(JSON.stringify(frames))
