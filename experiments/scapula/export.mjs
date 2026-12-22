import bench from '../../src/motions/bench/index.js'

// Freeze the baseline so a new optimizer result cannot change this experiment.
const model = bench.createModel()
const frames = []
for (const retract of [-10, 0, 5, 10, 15]) {
  const side = {retract, travel:0, lift:0, up:4, flare:75, palm:19, shrug:0}
  const params = {grip:76, touch:9, stop:0, follow:true, anchor:19, l:{...side}, r:{...side}}
  for (const phase of [0.51, 0.66, 0.72, 0.78, 0.86]) {
    const {S,E,W,G} = model.solve(params, phase, {massKg:16}).r
    // MotionLab to right arm in thorax coordinates (anterior, superior, right).
    const points = [S,E,W,G].map(({x,y,z}) => [y,-z,-x])
    frames.push({retract, phase, points})
  }
}
console.log(JSON.stringify(frames))
