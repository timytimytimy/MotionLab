import {createInterface} from 'node:readline'
import {elbowPaths,scaledLeg} from '../../src/biomechanics/human/leg/scaled.js'
import {bundles,properties} from '../../src/biomechanics/human/leg/index.js'
for await(const line of createInterface({input:process.stdin})){
 const {id,key,i,name,q,scale,angle}=JSON.parse(line)
 let v
 if(q){
  const leg=properties(q,true)
  scaledLeg(leg,q,scale)
  v=['glmax1','recfem','vaslat'].map((k,n)=>{
   const j=bundles.indexOf(k)
   return [leg.pathLengths[j],leg.arms[j][n?2:0]]
  })
 }else v=elbowPaths(angle,scale)
 console.log(JSON.stringify({id,key,i,name,q,scale,angle,v}))
}
