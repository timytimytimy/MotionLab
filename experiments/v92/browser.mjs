// Numerical check of the browser WASM series kernel, in relaxed postures.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {compileHuman} from '../../src/simulation/contract.js'
import {scaledLeg} from '../../src/biomechanics/human/leg/scaled.js'
import {elasticLeg} from '../../src/biomechanics/human/leg/contractile.js'
import {bundles} from '../../src/biomechanics/human/leg/index.js'
import {discSection} from '../../src/biomechanics/human/section-load.js'
import {tissue} from '../../src/biomechanics/human/column.js'
import ref from './anchors.json' with {type:'json'}
const lines=readFileSync(process.argv[2],'utf8').trim().split('\n')
const p=ref.passive
let max=0
for(const h of p.hipDeg)for(const k of p.kneeDeg){
 const leg={arms:[],capacity:[],passive:[],pathLengths:[]}
 const g=scaledLeg(leg,[h,0,k,0],compileHuman({}).personal.scale)
 const relaxed=elasticLeg(leg,g,1,()=>1,'volume')
 let m=0
 for(const name of Object.keys(ref.efov.lengthCmSD)){
  const i=bundles.indexOf(name)
  m-=leg.arms[i][0]*relaxed.passive[i]
 }
 const line=lines.find(s=>s.startsWith('passive '+h+' '+k+' '))
 const other=Number(line.split(' ').at(-1))
 console.log('relaxed hip Nm',h,k,m,other)
 max=Math.max(max,Math.abs(m-other))
}
assert.ok(max<.2)
const samples=[]
for(const i of [1,3])for(const theta of ref.disc.anglesDeg){
 const N=ref.disc.loadN,M=tissue(i,theta*5,0).disc
 const d=discSection(i,N,M)
 samples.push([i,N,M,d.nucleus,d.centre.pressureMM])
}
console.log(JSON.stringify(samples))
