// Use the installed motion solver, including its wrist/landing linkage.
import bench from '../../src/motions/bench/index.js'
import {writeFileSync} from 'node:fs'
import {combinations,phases,retractions} from '../../src/motions/bench/grid-spec.js'
const model=bench.createModel()
const path=process.argv[2]
for(const key of combinations()){
  const [grip,flare,palm,touch,stop]=key
  const p={...bench.makePreset('still'),grip,touch,stop}
  const frames=[]
  for(const retract of [...retractions.slice(2),...retractions.slice(0,2).reverse()]){
    for(const side of ['l','r'])Object.assign(p[side],{retract,flare,palm})
    for(const t of phases){
      const phase=t/100
      const {S,E,W,G}=model.geometry(p,phase).r
      frames.push({phase,retract,elevation_shift:-5,points:[S,E,W,G].map(({x,y,z})=>[y,-z,-x])})
    }
  }
  writeFileSync(path+'/'+key.join('_')+'.json',JSON.stringify(frames))
}
