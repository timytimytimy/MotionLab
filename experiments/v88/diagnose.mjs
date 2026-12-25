import {compileHuman} from '../../src/simulation/contract.js'
import {scaledLeg} from '../../src/biomechanics/human/leg/scaled.js'
import {unit} from '../../src/biomechanics/human/leg/contractile.js'
import tendon from '../../src/biomechanics/human/leg/tendons.json' with {type:'json'}
import {bundles} from '../../src/biomechanics/human/leg/index.js'
const p=compileHuman({}).personal
for(const x of [0,30,60,90,120,150]){
 const leg={arms:[],capacity:[],passive:[],pathLengths:[]}
 const g=scaledLeg(leg,[x,0,90,0],p.scale)
 let net=0
 const rows=bundles.flatMap((id,i)=>{
  const a=-leg.arms[i][0]
  if(a<.001)return []
  const [F,S,O]=tendon.paths[id],L=leg.pathLengths[i],u=unit(i,L,S,O,F,F,F)
  net+=a*u.full
  return [[id,...[a*1000,L*1000,u.read(u.full).normalized,u.idle*a,(u.full-u.idle)*a].map(x=>+x.toFixed(2))]]
 })
 console.log(x,net,rows.sort((a,b)=>b[5]-a[5]).slice(0,10))
}
