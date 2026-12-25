// Diagnostic interventions only. These fits are not substitute production outputs.
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse,inverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import {step} from '../../src/simulation/motor-cycle.js'
import {taskFor} from '../../src/tasks/lifts.js'
import {segments} from '../../src/biomechanics/human/segments.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const cases=readFileSync(new URL('sweep.jsonl',import.meta.url),'utf8').trim().split('\n').map(JSON.parse)
const profiles={base:{},long:{height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03},
 stress:{height:1.68,kg:80,thigh:1.1,shin:.95,torso:.93,upper:.94,lower:.93,hip:1.08,shoulder:1.05}}
for(const {id,key,name,balance,gap} of cases.filter(r=>r.balance||r.gap)){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 const t=recordTrial(m,m.makePreset(name),profiles[key],100)
 const task=m.task??taskFor(id)
 const stats={id,key,name,balance,gap,staticBalanced:0,noHistoryFeasible:0,doubleStrengthFeasible:0,peakRemaining:0}
 for(const f of analyzeTrial(m,t)){
  const b=f.simulation.motor
  if(!b){
   const p={grip:t.gripM*100}
   const loads=segments(f,p).map(({name,m,pos})=>({id:name,point:pos,forceN:[0,m*9.81,0],coupleNm:[0,0,0]}))
   const d=inverse(f,p,null,null,.05,true,task,loads)
   if(!d.error)stats.staticBalanced++
  }else if(b.unmet>.1){
   const probe=power=>step(f,{task,unified:true,activationDynamics:true,power},undefined,.05).unmet
   const missing=probe(1)
   if(missing<=.1)stats.noHistoryFeasible++
   if(probe(2)<=.1)stats.doubleStrengthFeasible++
   stats.peakRemaining=Math.max(stats.peakRemaining,missing)
  }
 }
 stats.peakRemaining=+stats.peakRemaining.toFixed(3)
 console.log(JSON.stringify(stats))
}
