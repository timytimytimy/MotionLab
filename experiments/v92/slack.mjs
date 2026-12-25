import {compileHuman} from '../../src/simulation/contract.js'
import {scaledLeg} from '../../src/biomechanics/human/leg/scaled.js'
import {elasticLeg} from '../../src/biomechanics/human/leg/contractile.js'
import {bundles} from '../../src/biomechanics/human/leg/index.js'
const s=compileHuman({}).personal.scale
function onset(k){
 const leg={arms:[],capacity:[],passive:[],pathLengths:[]}
 const g=scaledLeg(leg,[0,0,k,0],s)
 const u=elasticLeg(leg,g,1,()=>1,'volume').tissues[bundles.indexOf('semiten')]
 return u.read(u.force(.01)).passiveN
}
const values=Array.from({length:361},(_,i)=>onset(90-i*.25))
if(!values.every(Number.isFinite))throw Error('invalid force')
const i=values.findIndex(v=>v>0)
if(i>0){
 let lo=90-i*.25,hi=lo+.25
 for(let j=0;j<20;j++){
  const m=(lo+hi)/2
  if(onset(m)>0)lo=m
  else hi=m
 }
 console.log('WASM ST onset deg',lo,hi)
}else console.log('no onset in [0,90]','max N',Math.max(...values))
