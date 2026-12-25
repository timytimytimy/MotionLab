import {readFileSync} from 'node:fs'
import {Vector3} from 'three'
import {compileHuman} from '../../src/simulation/contract.js'
import {cuffPaths} from '../../src/biomechanics/human/upper-paths.js'
import {pectoralPaths} from '../../src/biomechanics/human/pectoral.js'
import {norm,sub} from '../../packages/engine/motor.js'
const scale=compileHuman({}).personal.scale
let stations=0,work=0,stationError=0,armError=0
for(const line of readFileSync(process.argv[2],'utf8').trim().split('\n')){
 const r=JSON.parse(line)
 for(const s of ['l','r']){
  const mirror=([x,y,z])=>[s==='l'?z:-z,y,x]
  const j={['scapula_'+s]:{orientation:[0,0,0,1]}}
  const pose=(axis,t)=>{
   const p=[r.hum,r.front,r.out].map(x=>new Vector3(...mirror(x)).applyAxisAngle(axis,t).toArray())
   return [...cuffPaths(j,s,scale,...p),...pectoralPaths(s,scale,...p)]
  }
  for(let i=0;i<3;i++){
   const axis=new Vector3().setComponent(i,1)
   const a=pose(axis,0),b=pose(axis,-1e-6),c=pose(axis,1e-6)
   a.forEach((v,k)=>{
    if(!i&&r.stations[v.id]){
     stationError=Math.max(stationError,norm(sub(v.insert,mirror(r.stations[v.id]))));stations++
    }
    const fd=(b[k].length-c[k].length)/2e-6
    armError=Math.max(armError,Math.abs(fd-v.arm[i]));work++
   })
  }
 }
}
console.log({stations,stationError,work,armError})
if(!(stations===720&&work===2970&&stationError<1e-6&&armError<1e-6))throw Error('station or virtual work mismatch')
