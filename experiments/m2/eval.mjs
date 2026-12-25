import {createInterface} from 'node:readline'
import atlas from '../../src/biomechanics/human/leg/physiology.json' with {type:'json'}
import {scaledLeg} from '../../src/biomechanics/human/leg/scaled.js'
const cache=new Map()
for await(const line of createInterface({input:process.stdin})){
 const {id,key,name,i,q,scale,native}=JSON.parse(line)
 const tag=JSON.stringify([scale,q.map(x=>+x.toFixed(7))])
 if(!cache.has(tag)){
  const leg={arms:[],pathLengths:[],capacity:[],passive:[]}
  const {paths}=scaledLeg(leg,q,scale)
  const values={}
  let j=0
  for(const {names,indices} of atlas.blocks)for(const k of names){
   const path=paths[k]
   const actual=[leg.pathLengths[j],...indices.map(t=>leg.arms[j][t])]
   values[k]=actual.map((v,n)=>+(1000*(v-native[k][n])).toFixed(6))
   if(path.seam||!path.settled)throw Error('unresolved branch '+tag+' '+k)
   j++
  }
  cache.set(tag,values)
 }
 console.log(JSON.stringify({id,key,name,i,q,values:cache.get(tag)}))
}
