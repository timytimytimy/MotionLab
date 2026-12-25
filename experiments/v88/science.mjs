import {hipReference} from '../../src/biomechanics/human/hip-dynamometry.js'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {calibration} from '../../src/biomechanics/human/strength.js'
import {compileHuman} from '../../src/simulation/contract.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import squat from '../../src/motions/squat/index.js'
import bench from '../../src/motions/bench/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
// PMC5534143 Table 2, illustrative group mean direction. Never fit these observations.
const p=compileHuman({}).personal
const c=calibration(p).hipMVC
const active=[0,30,90].map(x=>c.posture(x,90)(1)/(p.mass.kg*p.profile.height))
function benchmark(name,values,reference){
 const agreement=values.slice(1).map((x,i)=>Math.sign(x-values[i])===Math.sign(reference[i+1]-reference[i]))
 console.log({name,values,reference,agreement})
}
benchmark('hip Nm/(kg m) active ceiling vs net MVC',active,[.83,1.14,1.43])
function run(m,kg,retract){
 const t=m.makePreset(m.initial)
 if(retract!==undefined)t.l.retract=t.r.retract=retract
 const rows=[...analyzeTrial(m,recordTrial(m,t,{},kg,61))]
 if(rows.some(f=>f.error))throw Error('missing frames')
 console.log(m.id,kg,retract,'partial',rows.filter(f=>!f.feasible).length)
 return rows
}
// Compare direction only. Implant data and model shaft reactions differ.
const bend=run(squat,0)
const knee=f=>f.simulation.motor.l.joints.shin.total/(p.mass.kg*9.81)
const bottom=bend.reduce((a,b)=>a.personalQ.l[2]>b.personalQ.l[2]?a:b)
for(const phase of [bend.slice(0,bottom.index+1),bend.slice(bottom.index)])console.log('unloaded TF and PF peaks BW',Math.max(...phase.map(knee)),Math.max(...phase.map(f=>f.simulation.motor.l.patella.patellofemoralN/(p.mass.kg*9.81))))
console.log('knee BW at start / deepest, angles',...[bend[0],bottom].map(f=>[knee(f),f.personalQ.l[2],f.validity]))
// Direction of a single-parameter perturbation, not an instrumented replica.
const tests=[]
for(const angle of [0,10]){
 const rows=run(bench,16,angle)
 const peak=fn=>Math.max(...rows.map(fn))
 console.log('shoulder force N, shear N, cuff N at separate peaks',
  peak(f=>f.simulation.motor.l.joints.upper_arm.total),peak(f=>f.simulation.tissues.l.shoulder.shear),
  peak(f=>Math.hypot(...f.simulation.motor.l.joints.upper_arm.cuffN)))

 const average=fn=>rows.reduce((s,f)=>s+fn(f),0)/rows.length
 const cuff=['supraspinatus','infraspinatus','subscapularis','teres_minor']
 const result={compression:average(f=>f.simulation.tissues.l.shoulder.axial),
  posterior:average(f=>-f.simulation.tissues.l.shoulder.socket.ap)}
 for(const id of cuff)result[id]=average(f=>f.simulation.motor.l.names.find(x=>x.id===id).activation)
 tests.push(result)
}
console.log('16 kg, left, temporal means. Direction test against Noteboom et al., not matched samples.')
for(const k of Object.keys(tests[0])){
 const [base,retracted]=tests.map(t=>t[k])
 console.log(k,base,retracted,retracted<base?'decreased':'not decreased')
}

const normalized=v=>v.map(t=>t/v.at(-1))
const expected=normalized([.83,1.14,1.43])
for(const v of [active,[0,30,90].map(hipReference)]){
 const delta=normalized(v).map((x,i)=>x-expected[i])
 console.log('shape vs held-out ratios, rmse',normalized(v),Math.hypot(...delta)/Math.sqrt(delta.length))
}
