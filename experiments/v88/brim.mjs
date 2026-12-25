import {readFileSync} from 'node:fs'
import {geometry} from '../../src/biomechanics/human/leg/geometry.js'
const r={n:0,negative:[0,0],maxLength:0,maxArm:0,over5mm:0,seams:0}
for(const line of readFileSync(process.argv[2],'utf8').trim().split('\n')){
 const [body,s,q,native]=JSON.parse(line),g=geometry(q,s)
 for(const [j,id] of ['psoas','iliacus'].entries()){
  const p=g[id],a=p.arms[0]
  r.n++
  r.negative[0]+=+(native[j][1]<0)
  r.negative[1]+=+(a<0)
  r.seams+=+!!p.seam
  const d=Math.abs(a-native[2+j][1])
  r.maxLength=Math.max(r.maxLength,Math.abs(p.length-native[2+j][0]))
  r.maxArm=Math.max(r.maxArm,d)
  r.over5mm+=+(d>.005)
 }
}
console.log(r)
if(r.n!==7488||r.negative[1]||r.maxLength>.0002||r.maxArm>.002||r.seams)throw Error('brim validation')
