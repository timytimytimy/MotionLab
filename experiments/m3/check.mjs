import {unit} from '../../src/biomechanics/human/leg/contractile.js'
import {bundles} from '../../src/biomechanics/human/leg/index.js'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const rows=JSON.parse(readFileSync(process.argv[2]))
const errors=rows.map(([k,L,T,O,a,n,e,last,dt])=>{
 const u=unit(bundles.indexOf(k),L,T,O,1)
 const f=u.force(a,last,dt),read=u.read(f,1,last,dt)
 return [Math.abs(n-f),Math.abs(read.strain-e),Math.abs(read.errorN)]
})
for(let i=0;i<3;i++){
 const a=errors.map(row=>row[i]).sort((a,b)=>a-b)
 console.log(['F/F0','strain','balance'][i],a.length,a[Math.floor(.95*a.length)],a.at(-1))
 assert.ok(a.at(-1)<[.001,.0002,1e-6][i])
}
