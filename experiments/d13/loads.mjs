import {gunzipSync} from 'node:zlib'
import {readFileSync,writeFileSync} from 'node:fs'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {prepareLimb} from '../../src/biomechanics/human/motor-limbs.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
for(const id of ['bench','deadlift','sumo-deadlift']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 for(const [key,p] of Object.entries({base:{},long:{height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03},short:{height:1.63,kg:66,thigh:.95,shin:1.04,torso:1.04,upper:.97,lower:1.04,hip:.97,shoulder:.97},forearm:{lower:1.04},wide:{hip:1.08,shoulder:1.07,upper:.96,lower:.97}})){
 const trial=recordTrial(m,m.makePreset(m.initial),p,100)
 const inputs=[]
 for(const f of analyzeTrial(m,trial)){
  const inv=f.simulation.inverse
  const get=()=>prepareLimb(f,'l',{unified:true,task:{supine:id==='bench'},power:1}).blocks
  const blocks=get(),hand=inv.grip.contacts.find(h=>h.id==='hand-l')
  const foot=inv.contacts.filter(x=>x.id==='foot-l')
  for(const name of (id==='bench'?['upper_arm','forearm','hand']:['thigh','shin','foot'])){
   const p=f.joints[name+'_l'].world,pt=id==='bench'?hand.point:foot[0].point
   const m=inv.rows[name+'_l'].momentNm
   const sign=id==='bench'?1:-1
   m[1]+=sign*(pt[2]-p[2]);m[2]-=sign*(pt[1]-p[1])
  }
  const b=get()
  const data=blocks.map(({arms,caps,target},i)=>({arms,caps,target,d:b[i].target.map((v,j)=>v-target[j])}))
  inputs.push({data,hand:hand.forceN,foot:foot.map(x=>x.forceN)})
 }
 writeFileSync(process.argv[2]+'/'+id+'-'+key+'.json',JSON.stringify(inputs))
 }
}
