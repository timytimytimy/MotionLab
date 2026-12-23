// Fixed 60 Hz producer. The OpenSim task is quasi-static, so match the
// lowering half to the same depth on the ascent, just as in the atlas.
import bench from '../../src/motions/bench/index.js'
const model=bench.createModel()
function frame(p,phase){
  const f=model.solve(p,phase,{muscles:false})
  const {points:g,contacts}=f.simulation.chains.r
  return {phase,retract:f.r.retract,elevation_shift:-5,
    points:[g.S,g.E,g.W,contacts[0].point].map(([x,y,z])=>[y,-z,-x])}
}
function query(t,flare){
  const phase=t<.46?1-.44*t/.46:t<.56?.51:t
  const p=bench.makePreset('optimal')
  if(flare!==undefined)p.l.flare=p.r.flare=flare
  const target=frame(p,phase)
  for(const s of ['l','r'])Object.assign(p[s],{travel:0,retract:0})
  return {target,neutral:frame(p,phase).points,neutralBottom:frame(p,.51).points}
}
const playback=Array.from({length:240},(_,i)=>query(i/240))
const slider=Array.from({length:120},(_,i)=>query(.51,Math.round(80-45*Math.abs(1-i/60))))
console.log(JSON.stringify({playback,slider}))
