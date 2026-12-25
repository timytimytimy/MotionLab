// Node-only counterfactual. Keep inputs, strength, controls and thresholds fixed.
// No parameter switch is included in the application.
import {registerHooks} from 'node:module'
import {spawnSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
const variants={
 bone:'.02303131741*s.thigh',
 separate:"(posteriorBed+(name==='semimem'?deep/2:conjoint/2))*s.hip",
 stacked:"(posteriorBed+(name==='semimem'?deep/2:deep+conjoint/2))*s.hip"
}
if(!process.argv[2]){
 for(const k of Object.keys(variants)){
  const r=spawnSync(process.execPath,[fileURLToPath(import.meta.url),k],{stdio:'inherit'})
  if(r.status!==0)throw Error(k)
 }
}else{
 const k=process.argv[2]
 let replaced=false
 registerHooks({load(url,context,next){
  const r=next(url,context)
  if(!url.endsWith('/human/leg/geometry.js'))return r
  const src=r.source.toString()
  if(!src.includes(variants.stacked)||!Object.hasOwn(variants,k))throw Error('guide')
  replaced=true
  return {...r,source:src.replace(variants.stacked,variants[k])}
 }})
 const {connectInverse}=await import('../../src/biomechanics/human/inverse.js')
 const {recordTrial,analyzeTrial}=await import('../../src/simulation/trial.js')
 const {default:m}=await import('../../src/motions/deadlift/index.js')
 const {readFileSync}=await import('node:fs')
 const {gunzipSync}=await import('node:zlib')
 connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
 const t=recordTrial(m,m.makePreset('forward'),{},100,61,{capacityMode:'size',weighting:'volume'})
 const rows=[...analyzeTrial(m,t)].map(f=>f.simulation.motor)
 if(!replaced||rows.length!==61)throw Error('invalid experiment')
 const peak=fn=>Math.max(...rows.map(fn))
 console.log(k,{gaps:rows.filter(b=>b.unmet>.1).length,unmet:peak(b=>b.unmet),
  compression:peak(b=>b.spine.discs[0].compression),bflhPassive:peak(b=>b.l.fibers.bflh.passiveN)})
}
