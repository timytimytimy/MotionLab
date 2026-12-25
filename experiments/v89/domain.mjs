import {geometry} from '../../src/biomechanics/human/leg/geometry.js'
import {compileHuman} from '../../src/simulation/contract.js'
let jumps=0,seams=0,worst=0,n=0
for(const p of [{},{height:1.8,kg:97,thigh:1.05,torso:.96,hip:1.02},{height:1.68,kg:80,thigh:1.1,shin:.95,hip:1.08}]){
 const s=compileHuman(p).personal.scale
 for(const y of [-50,-30,0,20])for(const k of [0,90,140]){
  let last
  for(let x=-20;x<=155;x++){
   const g=geometry([x,y,k,0],s)
   for(const id of ['semimem','semiten','bflh','addmagIsch']){
    const v=g[id]
    n++
    if(!v.settled||v.seam)seams++
    if(last){
     const u=last[id],delta=Math.abs(v.length-u.length+Math.PI/360*(u.arms[0]+v.arms[0]))
     if(delta>.0001){jumps++;if(jumps<4)console.log(id,[x,y,k],delta,u.branch,v.branch)}
     worst=Math.max(worst,delta)
    }
   }
   last=g
  }
 }
}
console.log({n,seams,jumps,worst})
if(seams||jumps)throw Error('posterior path')
