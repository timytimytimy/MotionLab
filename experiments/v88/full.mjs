import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import bench from '../../src/motions/bench/index.js'
import {Vector3,Quaternion} from 'three'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const angle of [0]){
 const p=bench.makePreset("neutralScapula")
 p.l.retract=p.r.retract=angle
 const t=recordTrial(bench,p,{},100,61)
 for(const f of analyzeTrial(bench,t)){
  if(f.index!==30)continue
  for(const name of ['spine_05','clavicle_l','scapula_l','upper_arm_l','forearm_l']){
   const {world,orientation}=f.joints[name],q=new Quaternion(...orientation)
   console.log(angle,name,...[world,...[[1,0,0],[0,1,0],[0,0,1]].map(v=>new Vector3(...v).applyQuaternion(q).toArray())].map(a=>a.map(x=>+x.toFixed(3))))
  }
  const b=f.simulation.motor
  console.log(b.l.attachments.pectoralis_major_clavicular,b.l.attachments.pectoralis_major_sternocostal,b.l.attachments.deltoid_anterior,b.unmet)
  console.log(b.l.joints.upper_arm,b.l.names.filter(x=>x.sum>10).map(x=>[x.id,+x.sum.toFixed(1)]).slice(-17))
 }
}
