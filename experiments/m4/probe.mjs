import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import {prepareTrunk} from '../../src/biomechanics/human/motor-column.js'
import {prepareLimb} from '../../src/biomechanics/human/motor-limbs.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const id of ['deadlift','squat','sumo-deadlift','bench']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 const t=recordTrial(m,m.makePreset(m.initial),{},100,61,{capacityMode:'size'})
 for(const f of analyzeTrial(m,t)){
  if(![0,8,19,30,44,59].includes(f.index))continue
  const o={power:1,unified:true,capacityMode:'size',task:t.spec.task}
  const {block}=prepareTrunk(f,o)
  const {blocks:[leg]}=prepareLimb(f,'l',o)
  const b=f.simulation.motor
  console.log(JSON.stringify({id,i:f.index,q:f.personalQ.l,block,leg:{target:leg.target,arms:leg.arms,caps:leg.caps,passive:leg.passive},disc:b.spine.discs.map(d=>[d.moment,d.error]),pitch:f.columnPose,def:b.l.deficits}))
 }
}
