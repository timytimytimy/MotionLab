// Run from the repository root with Python OpenSim 4.6 in the environment.
import {spawnSync} from 'node:child_process'
import {problem,solveLeg} from '../src/families/lower-body/recruit.js'
import {resolveLoads} from '../src/simulation/kernel.js'
const cases=[]
for(const name of ['squat','deadlift','sumo-deadlift']){
 const m=(await import('../src/motions/'+name+'/index.js')).default,model=m.createModel()
 for(const key of [m.initial,'left'])for(const t of [0,.12,.23,.35,.5]){
  const p=m.makePreset(key),g=model.geometry(p,t)
  const input=problem(resolveLoads(g.loads.l),model.measure(p,t),g.toe,'l')
  cases.push({q:input.q,demand:input.demand,reference:solveLeg(input).sums})
 }
}
const run=spawnSync('python3',['scripts/sample-lower.py',process.argv[2],'--check'],
 {input:JSON.stringify(cases),encoding:'utf8'})
if(run.status)throw Error(run.stderr)
const errors=JSON.parse(run.stdout).map(({reference,...sample})=>{
 const result=solveLeg(sample)
 return result.sums.reduce((s,v,i)=>s+Math.abs(v-reference[i]),0)/result.sums.reduce((s,v)=>s+v,0)
})
console.log('Grouped relative L1 errors',errors.length,'mean',errors.reduce((a,b)=>a+b)/errors.length,'max',Math.max(...errors))
if(!errors.every(e=>e<.02))throw Error('Check moment arm curves and capacity interpolation')
