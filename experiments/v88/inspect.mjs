import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const id of ['bench','deadlift','squat','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 for(const angle of (id==='bench'?[0,10,undefined]:[undefined])){
  const p=m.makePreset(m.initial)
  if(angle!=null)p.l.retract=p.r.retract=angle
  const t=recordTrial(m,p,{},angle!=null?16:100,Number(process.argv[2]??15))
  const rows=[...analyzeTrial(m,t,{level:4})]
  const x=rows.map(f=>f.simulation.motor)
  const g=x.map(b=>b.l.joints.upper_arm.socket)
  console.log(id,angle,x.length,'gap',x.filter(b=>b.unmet>.1).length,'spine',x.filter(b=>b.spine.unmet>.1).length,'peak spine',Math.max(...x.map(b=>b.spine.unmet)),'off',g.filter(v=>v.deficitN>.01).length,'peak',Math.max(...g.map(v=>v.deficitN)),'axial',g.reduce((s,v)=>s+v.axial,0)/x.length,'post',-g.reduce((s,v)=>s+v.ap,0)/x.length)
 }
}
