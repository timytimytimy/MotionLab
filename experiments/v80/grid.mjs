import {readFileSync} from 'node:fs'
import {geometry} from '../../src/biomechanics/human/leg/geometry.js'
const stats={}
for(const row of readFileSync(process.argv[2],'utf8').trim().split('\n')){
 const [body,side,s,q,native]=JSON.parse(row)
 const g=geometry(q,s)
 for(const [j,name] of ['glmax2','glmax3'].entries()){
  const p=g[name],d=Math.abs(native[j][1]-p.arms[0])
  const k=[side,name,q[0]>120?'extended':'original'].join('/')
  const v=stats[k]??={n:0,peak:0,over5mm:0,negative:0}
  v.n++;v.peak=Math.max(v.peak,d);v.over5mm+=+(d>.005);v.negative+=+p.branch.endsWith('-1')
 }
}
console.table(stats)
