// Run from the repository root. Optional argument: RajagopalLaiUhlrich2023.osim
import {spawnSync} from 'node:child_process'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import conventional from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'
import {pullMeasures} from '../src/families/deadlift/balance.js'
import {resolveLoads} from '../src/simulation/kernel.js'
import {problem,solveLeg} from '../src/families/lower-body/recruit.js'
import atlas from '../src/biomechanics/human/leg/physiology.json' with {type:'json'}

const direct=[],summary=[],probes=[],angles=[]
for(const motion of [conventional,sumo]){
 const model=motion.createModel()
 for(const key of motion.menu[0].ids.filter(k=>k!=='custom')){
  const p=motion.makePreset(key)
  const beforeKnee=[]
  let limited=0,expanded=0,missing=0,zeroQuad=0,maxResidual=0,maxJump=0,prev
  for(let i=0;i<=120;i++){
   const t=motion.start+(.5-motion.start)*i/120,f=model.solve(p,t)
   for(const side of ['l','r']){
    const r=f.simulation.recruitment[side],c=f.simulation.chains[side]
    const b=problem(c,f.metrics,f.toe,side)
    if(r.limited.length)limited++
    if(r.gain>1+1e-8)expanded++
    if(!r.sums?.every(Number.isFinite)){missing++;continue}
    if(r.sums[1]<.05)zeroQuad++
    maxResidual=Math.max(maxResidual,r.residualNm)
    assert.deepEqual(model.muscleAt(p,t,side).sums,r.sums)
    if(side!=='l')continue
    if(t<.46&&f.equipment.bar.position[1]<=c.points.knee[1])beforeKnee.push(b.demand[2])
    if(prev)maxJump=Math.max(maxJump,...prev.map((v,j)=>Math.abs(v-r.sums[j])))
    prev=r.sums
    if([0,24,48,72,96,120].includes(i))direct.push({id:motion.id,key,i,q:b.q,demand:b.demand,reference:r.sums,limited:b.limited})
    if(i===0||i===120){
     angles.push({id:motion.id,key,i,pitch:f.metrics.pitch,hipDisplay:f.metrics.l.hipAngle,q:b.q,hip:f.metrics.l.hip,knee:f.metrics.l.knee,kneeZ:c.momentsNm.knee[2],demand:b.demand,forces:r.sums.slice(0,4)})
    }
    // Move both feet's assumed support points symmetrically in world X.
    // The total vertical load and whole-system moment stay unchanged.
    if(!i&&p.shift===0)for(const mm of [-20,0,20]){
     const loads=structuredClone(f.support)
     for(const s of ['l','r'])loads[s].contacts[0].point[0]+=(s==='l'?1:-1)*mm/1000
     const [a,d]=[loads.l,loads.r].map(x=>x.contacts[0])
     assert.ok(Math.abs(a.point[0]*a.forceN[1]+d.point[0]*d.forceN[1])<1e-8)
     const metrics=pullMeasures({...model.geometry(p,t),loads})
     const changed=problem(resolveLoads(loads.l),metrics,f.toe,'l')
     const alt=solveLeg(changed)
     probes.push({id:motion.id,key,mm,knee:changed.demand[2],quad:alt.sums?.[1]??null})
    }
   }
  }
  summary.push({id:motion.id,key,beforeKnee:[beforeKnee.length,Math.min(...beforeKnee),Math.max(...beforeKnee)],limited,expanded,missing,zeroQuad,maxResidual,maxJump})
 }
}
const out={summary,angles,probes}
if(process.argv[2]){
 const file=process.argv[2]
 assert.equal(createHash('sha256').update(readFileSync(file)).digest('hex'),atlas.sha256)
 const run=spawnSync('python3',['scripts/sample-lower.py',file,'--check'],{input:JSON.stringify(direct),encoding:'utf8',maxBuffer:8e6})
 if(run.status!==0)throw Error(run.stderr)
 out.native=JSON.parse(run.stdout).map(({id,key,i,reference,...b})=>{
  const r=solveLeg(b)
  const l1=r.sums.reduce((sum,v,j)=>sum+Math.abs(v-reference[j]),0)/r.sums.reduce((s,v)=>s+v,0)
  return {id,key,i,l1,quad:r.sums[1],webQuad:reference[1]}
 })
}
console.log(JSON.stringify(out,null,2))
