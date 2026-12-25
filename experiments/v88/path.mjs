import {geometry} from '../../src/biomechanics/human/leg/geometry.js'
import {compileHuman} from '../../src/simulation/contract.js'
const s=compileHuman({}).personal.scale
for(const x of [0,20,40,60,80,90,100,110,120,125,130,135,140,145,150,155]){
 const g=geometry([x,0,90,0],s)
 console.log(x,...['psoas','iliacus'].map(k=>[+(1000*g[k].length).toFixed(1),+(1000*g[k].arms[0]).toFixed(1),g[k].branch]))
}
