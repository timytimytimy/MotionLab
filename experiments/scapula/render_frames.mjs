import bench from '../../src/motions/bench/index.js'

const model=bench.createModel()
const [key,raw]=process.argv.slice(2)
const frames=[]
const phases=[.51,.62,.66,.72,.78,.82,.86,.9,.93,.96,.98,1]
for(const retract of (key==='core'?[-10,-7.5,-5,-2.5,0,2.5,5,7.5,10]:[-10,-5,0,5,10])){
  for(const phase of phases){
    const p=bench.makePreset('still')
    if(key.startsWith('pair'))p.grip=Number(key.slice(4))
    if(key==='grip'||key==='touch'||key==='stop')p[key]=Number(raw)
    for(const s of ['l','r']){
      p[s].retract=retract
      if(key.startsWith('pair'))p[s].flare=Number(raw)
      if(key==='palm'||key==='flare')p[s][key]=Number(raw)
    }
    const {S,E,W,G}=model.geometry(p,phase).r
    frames.push({phase,retract,points:[S,E,W,G].map(({x,y,z})=>[y,-z,-x])})
  }
}
console.log(JSON.stringify(frames))
