import posterior from '../v91/held.mjs'
import corrected from "../v88/held.mjs"
import assert from 'node:assert/strict'
import {properties} from '../../src/biomechanics/human/leg/index.js'
import {scaledLeg,nativeElbowPaths} from '../../src/biomechanics/human/leg/scaled.js'
import atlas from '../../src/biomechanics/human/leg/physiology.json' with {type:'json'}
import ref from './reference.json' with {type:'json'}
import heldout from './heldout.json' with {type:'json'}
import arcs from '../m2/arcs.json' with {type:'json'}
const raw=[]
const errors=[[],[],[],[]]
for(const [caseIndex,row] of heldout.entries()){
 const [thigh,hip,shin,h]=row.scales
 const scale={thigh,hip,shin,h,upper:thigh,shoulder:hip,lower:shin}
 for(const [j,q] of ref.poses.entries()){
  const leg=properties(q,true),{points}=scaledLeg(leg,q,scale)
  for(const [n,p] of points.glmax1.entries())for(let c=1;c<=3;c++)assert.ok(Math.abs(p[c]-row.anchor[n][c])<1e-6)
  let i=0
  for(const [b,block] of atlas.blocks.entries())for(const entry of row.leg[b][j]){
   const name=atlas.blocks.flatMap(t=>t.names)[i]
   const [length,...arms]=posterior[caseIndex][j][name]??corrected[caseIndex][j][name]??entry
   const reference=arcs[caseIndex][j][atlas.blocks.flatMap(b=>b.names)[i]]
   raw.push(Math.abs(leg.pathLengths[i]-length)*1000)
   // For two simultaneous wraps the native total can be shorter than
   // the path through its own tangencies. Require the independent arc sum.
   if(reference)assert.ok(Math.abs(reference[0]-length)<1e-6)
   const measured=reference?.[2]===6?reference[1]:length
   errors[0].push(Math.abs(leg.pathLengths[i]-measured)*1000)
   block.indices.forEach((axis,k)=>errors[1].push(Math.abs(leg.arms[i][axis]-arms[k])*1000))
   i++
  }
 }
 row.elbow.forEach((paths,j)=>nativeElbowPaths(j*15,scale).forEach((x,i)=>x.forEach((v,k)=>errors[2+k].push(Math.abs(v-paths[i][k])*1000))))
}
console.log('unmodified OpenSim max length error (mm)',Math.max(...raw))
for(const [i,a] of errors.entries()){
 a.sort((x,y)=>x-y)
 const p=a[Math.floor(.95*a.length)]
 console.log(['leg length','leg arm','elbow length','elbow arm'][i],a.length,p,a.at(-1))
 assert.ok(p<[1,1,.25,.1][i]&&a.at(-1)<[3,4,.5,.2][i])
}
