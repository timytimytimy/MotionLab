// First export off-grid cases, then compare a separate OpenSim run to sample().
import {readFileSync,writeFileSync} from 'node:fs'
import bench from '../../src/motions/bench/index.js'
import {depth} from '../../src/motions/bench/solver.js'
import {sample,regions,total} from '../../src/motions/bench/tension.js'
import {solutionAt} from '../../src/motions/bench/strength-atlas.js'
import {strengthForRatio} from '../../src/motions/bench/capacity.js'
const [action,dir]=process.argv.slice(2)
const model=bench.createModel()
const poses=[[76,59,19,16,0],[72,69,15,12,4],[65,58,26,18,10],[80,73,28,14,3],[56,51,8,21,9]]
const times=[51,68,78,82,88,93,98,100]
const strength=strengthForRatio(1)
let matched=0,blocked=0,gaps=0
const errors=regions.map(()=>[])
for(const key of poses){
  const file=dir+'/'+key.join('_')+'.json'
  const [grip,flare,palm,touch,stop]=key
  const p={...bench.makePreset('optimal'),grip,touch,stop}
  for(const side of ['l','r'])Object.assign(p[side],{flare,palm})
  const frames=[]
  for(const t of times){
    const phase=t/100,retract=p.r.retract-p.r.travel*(1-depth(phase))
    for(const r of [0,retract]){
      const fixed={...p}
      for(const side of ['l','r'])fixed[side]={...p[side],travel:0,retract:r}
      const {S,E,W,G}=model.geometry(fixed,phase).r
      frames.push({phase,retract:r,elevation_shift:-5,points:[S,E,W,G].map(({x,y,z})=>[y,-z,-x])})
    }
  }
  if(action==='export'){writeFileSync(file,JSON.stringify(frames));continue}
  const {rows,errors:failed}=JSON.parse(readFileSync(file,'utf8'))
  if(failed.length)throw Error(JSON.stringify(failed))
  const start=matched
  const live=rows.filter(([,r])=>r!==0)
  gaps+=times.length-live.length
  for(const [t,r,,need,options] of live){
    const exact=solutionAt({need,options:options.map(([scale,peak,,...row])=>({scale,peak,row}))},strength)
    const pose=model.solve(p,t/100)
    if(Math.abs(pose.r.retract-r)>1e-6)throw Error('retraction mismatch')
    const prediction=sample(p,pose,100,2,-5,strength)
    if(!exact||prediction.error){
      console.log('excluded',key,t,need,prediction.error)
      blocked++
      continue
    }
    matched++
    regions.forEach(([,ids],i)=>errors[i].push(Math.abs(prediction.sums[i]-total(exact.row,ids))))
  }
  const grouped=errors.map(e=>e.slice(start))
  if(matched>start){
    const mae=e=>(e.reduce((a,b)=>a+b,0)/e.length).toFixed(2)
    console.log(key.join('_'),matched-start,'of',times.length,'MAE',mae(grouped.flat()),'pec minor',mae(grouped[2]))
  }
}
if(action==='check'){
  if(!matched || matched+blocked+gaps!==poses.length*times.length)throw Error('Incomplete holdout')
  console.log({matched,blocked,gaps})
  function report(name,e){
    console.log(name,'MAE',(e.reduce((a,b)=>a+b,0)/e.length).toFixed(2),'max',Math.max(...e).toFixed(2))
  }
  report('all',errors.flat())
  errors.forEach((e,i)=>report(regions[i][0],e))
}
