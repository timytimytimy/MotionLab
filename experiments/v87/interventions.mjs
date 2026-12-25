import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,createTrialSession} from '../../src/simulation/trial.js'
import {historyQuality} from '../../src/simulation/demand.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const id of ['squat','bench','deadlift','sumo-deadlift','elbow-demo']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 const hinge=id==='elbow-demo',kg=hinge?2:100
 const session=createTrialSession(),t=recordTrial(m,m.makePreset(m.initial),{},kg,15)
 const conditions=[{}, {drive:{axis:'elbow',minimum:.02}}]
 if(!hinge)conditions.push({breathing:[1,.1,1]},{drive:{axis:'knee',minimum:.02}})
 for(const [i,control] of conditions.entries()){
  const trace={...t,controls:{...t.controls,...control}}
  const rows=[...session.analyze(m,trace,{level:4})]
  assert.equal(rows[0].provenance.solve.reused,i?2:0)
  assert(rows.every(f=>!f.error&&f.simulation.tissues.l.elbow))
  const status=historyQuality(rows)
  if(control.breathing)assert(rows.every(f=>f.issues.some(v=>v.code==='pressure-limited')))
  const axis='l.'+(control.drive?.axis??'elbow')
  let peak=0
  for(const f of rows){
   const b=f.simulation.motor,p=f.simulation.physiology.axes[axis]
   assert(Math.abs(p.positive-p.negative-b.ledger.find(r=>r.axis===axis).muscle)<1e-6)
   peak=Math.max(peak,p.cancelled)
  }
  console.log(id,i,[...new Set(rows.flatMap(f=>f.issues.map(x=>x.code)))].join(','),'partial',status.filter(x=>x==='partial').length,'peak opposing Nm',peak.toFixed(3),'kPa',rows[0].simulation.motor.spine?.air)
 }
}
