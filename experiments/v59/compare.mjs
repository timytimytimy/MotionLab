import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {inertialLoads} from '../../src/simulation/wasm/inverse.js'
const read=f=>readFileSync(f,'utf8').trim().split('\n').map(JSON.parse)
const poses=read(process.argv[2]),targets=read(process.argv[3])
assert.equal(targets.length,404)
let max=0
for(const [n,{id,i,parts}] of poses.entries()){
 const r=targets[n]
 assert.equal(r.id,id);assert.equal(r.i,i)
 const v=inertialLoads(poses[n-Math.min(i,2)].parts,parts,poses[n+Math.min(100-i,2)].parts,.08)
 v.forEach((x,j)=>[...x.coupleNm,...x.forceN].forEach((y,k)=>{max=Math.max(max,Math.abs(y-r.w[j][k]))}))
}
console.log('max absolute component error',max)
assert.ok(max<1e-6)
