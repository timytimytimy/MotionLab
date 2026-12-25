// Run from the repository root. Diagnostics deliberately include infeasible poses.
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {connectInverse} from '../../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../../src/simulation/trial.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const profiles={base:{},long:{height:1.8,kg:97,thigh:1.05,torso:.96,upper:1.03,lower:.98,hip:1.02,shoulder:1.03},
 stress:{height:1.68,kg:80,thigh:1.1,shin:.95,torso:.93,upper:.94,lower:.93,hip:1.08,shoulder:1.05}}
const round=x=>Math.round(x*1000)/1000
for(const id of ['squat','bench','deadlift','sumo-deadlift','elbow-demo']){
 const m=(await import('../../src/motions/'+id+'/index.js')).default
 for(const [key,p] of Object.entries(profiles))for(const name of Object.keys(m.presets).filter(x=>x!=='custom')){
  const row={id,key,name,n:0,balance:0,gap:0,domain:0,hand:0,maxHandMM:0,offAxisNm:0,maxGapNm:0,axis:'',maxGripN:0,above550:0,flags:{}}
  try{
   const t=recordTrial(m,m.makePreset(name),p,id==='elbow-demo'?5:100)
   for(const f of analyzeTrial(m,t)){
    row.n++
    const mark=k=>(row.flags[k]??=[]).push(row.n)
    const {inverse:d,motor:b}=f.simulation
    if(f.gripGap>.05)row.hand++
    row.maxHandMM=Math.max(row.maxHandMM,(f.gripGap??0)*1000)
    if(!b){mark("balance");row.balance++;row.failure=f.error;continue}
    if(b.unmet>.1){mark("gap");row.gap++}
    for(const k of new Set([...b.l.limited,...(b.r?.limited??[])]))mark(k)
    if(b.l.limited.length||b.r?.limited.length)row.domain++
    if(b.spine)for(const disc of b.spine.discs)row.offAxisNm=Math.max(row.offAxisNm,Math.hypot(...disc.offAxisNm))
    const grip=Math.max(0,...(d.grip?.contacts??[]).filter(c=>c.id.startsWith('hand-')).map(c=>Math.hypot(...c.forceN)))
    row.maxGripN=Math.max(row.maxGripN,grip)
    if(grip>550){mark("above550");row.above550++}
    for(const a of b.ledger)if(Math.abs(a.error)>row.maxGapNm){row.maxGapNm=Math.abs(a.error);row.axis=a.axis;row.peak=row.n}
   }
  }catch(e){row.exception=e.message}
  for(const k of ['maxHandMM','maxGapNm','offAxisNm','maxGripN'])row[k]=round(row[k])
  if(!row.maxGapNm){row.axis='';delete row.peak}
  console.log(JSON.stringify(row))
 }
}
