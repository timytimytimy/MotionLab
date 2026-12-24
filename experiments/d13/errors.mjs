import {readFileSync,readdirSync} from 'node:fs'
import {properties,bundles} from '../../src/biomechanics/human/leg/index.js'
import {scaledLeg} from '../../src/biomechanics/human/leg/scaled.js'
const read=path=>JSON.parse(readFileSync(path))
const [source,ref]=process.argv.slice(2)
const errors=[[],[],[]]
for(const name of readdirSync(ref)){
 const rows=read(source+'/'+name)
 const reference=read(ref+'/'+name)
 for(const [j,{q,arms,length,passive}] of reference.entries()){
  if(q[0]<=120)continue
  const p=properties(q,true)
  scaledLeg(p,q,rows[j].scale)
  for(let i=0;i<25;i++){
   const log=(n,v)=>errors[n].push([Math.abs(v),name,j,bundles[i]])
   log(0,1000*(p.pathLengths[i]-length[i]))
   for(let a=0;a<2;a++)log(1,1000*(p.arms[i][a]-arms[a][i]))
   log(2,p.passive[i]-passive[i])
  }
 }
}
for(const a of errors){
 a.sort(([x],[y])=>x-y)
 console.log(a.length,a[Math.floor(.95*a.length)],a.at(-1))
 const worst={}
 for(const [v,k,j,n] of a)worst[n]=v
 console.log(Object.entries(worst).sort((a,b)=>b[1]-a[1]).slice(0,4))
}
