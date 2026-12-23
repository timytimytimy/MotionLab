// Fixed, off-grid motion settings. Pair the same phase with and without travel.
// node kernel_cases.mjs export|compare <directory>
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs'
import {join} from 'node:path'
import bench from '../../src/motions/bench/index.js'
import {regions,total} from '../../src/motions/bench/regions.js'
import {solutionAt} from '../../src/motions/bench/strength-atlas.js'
import {defaultStrength} from '../../src/motions/bench/capacity.js'
import {change} from '../../src/simulation/kernel.js'
import cases from './kernel-cases.json' with {type:'json'}

const [, ,action,dir]=process.argv
if(!dir||!['export','compare'].includes(action)) throw Error('export|compare <directory>')
if(action==='export')mkdirSync(dir,{recursive:true})
const model=bench.createModel()
const xyz=([x,y,z])=>[y,-z,-x]
const comparisons=[]
const stats=regions.map(([name])=>({name,absolute:0,correct:0,reversed:0,silent:0,extra:0}))
let attempted=0,solved=0,matched=0,pairs=0,available=0
for(const key of cases){
  const [grip,flare,palm,touch,stop]=key
  const p={...bench.makePreset('optimal'),grip,touch,stop}
  for(const s of ['l','r'])Object.assign(p[s],{flare,palm})
  const zero=structuredClone(p)
  for(const s of ['l','r'])Object.assign(zero[s],{travel:0,retract:0})
  const path=join(dir,key.join('_')+'.json')
  const frames=[]
  const data=action==='compare'?JSON.parse(readFileSync(path,'utf8')):null
  if(data?.errors.length)throw Error('direct solver failure '+path)
  for(const t of [51,58,68,73,81,88,93,97]){
    const results=[]
    for(const input of [zero,p]){
      const phase=t/100
      const f=model.solve(input,phase)
      const {chains:{r:{points,contacts}},recruitment:heat}=f.simulation
      const retract=f.r.retract
      frames.push({phase,retract,elevation_shift:-5,points:[points.S,points.E,points.W,contacts[0].point].map(xyz)})
      if(!data)continue
      attempted++
      const row=data.rows.find(v=>v[0]===t&&Math.abs(v[1]-retract)<1e-6)
      if(!row)continue
      const record={need:row[3],options:row[4].map(([scale,peak,,...row])=>({scale,peak,row}))}
      const exact=solutionAt(record,defaultStrength)
      if(!exact)continue
      solved++
      results.push({truth:regions.map(([,ids])=>total(exact.row,ids)),estimate:heat.sums})
      if(!heat.sums)continue
      matched++
      stats.forEach((v,i)=>{v.absolute+=Math.abs(heat.sums[i]-results.at(-1).truth[i])})
    }
    if(results.length!==2)continue
    pairs++
    const [a,b]=results
    if(!a.estimate||!b.estimate)continue
    available++
    comparisons.push([key,t,frames.at(-1).retract,
      b.truth.map((x,i)=>x-a.truth[i]), b.estimate.map((x,i)=>x-a.estimate[i])])
    for(const [i,s] of stats.entries()){
      // 10 N is an evaluation tolerance, not a medical cutoff.
      const ref=change(b.truth[i],a.truth[i],10).direction
      const pred=change(b.estimate[i],a.estimate[i],10).direction
      if(ref)s[!pred?'silent':ref===pred?'correct':'reversed']++
      else if(pred)s.extra++
    }
  }
  if(!data)writeFileSync(path,JSON.stringify(frames))
}
if(action==='compare'){
  if(!matched||!available)throw Error('无可比数据')
  const report={attempted,solved,matched,pairs,available,
    meanAbsoluteN:stats.reduce((v,s)=>v+s.absolute,0)/(matched*stats.length),
    regions:stats.map(({absolute,...rest})=>({...rest,maeN:absolute/matched}))}
  console.log(JSON.stringify(report,null,2))
  if(process.argv[4]){
    const template=readFileSync(new URL('./verification.html',import.meta.url),'utf8')
    writeFileSync(process.argv[4],template.replace('/*DATA*/null',()=>JSON.stringify({report,comparisons})))
  }
}
