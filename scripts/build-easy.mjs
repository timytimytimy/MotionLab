import {gunzipSync} from 'node:zlib'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {analyzeTrial} from '../src/simulation/trial.js'
import {compress,trialFor} from '../src/easy/data.js'
import {cases,library} from '../src/easy/scenarios.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const dir=process.env.EASY_OUTPUT??'dist/client'
mkdirSync(dir,{recursive:true})
for(const id of process.argv.slice(2).length?process.argv.slice(2):Object.keys(library)){
 const motion=(await import('../src/motions/'+id+'/index.js')).default
 const data={}
 for(const scene of cases(id)){
  try{
   const trial=trialFor(motion,scene)
   const table=compress([...analyzeTrial(motion,trial,{level:4,joint:true})])
   const errors=table.values.filter(x=>x==null).length
   const partial=table.values.filter(x=>x?.[0]===0).length
   console.log(id,scene.id,errors,partial,table.seconds)
   data[scene.id]=table
  }catch(e){console.error(id,scene.id,e.stack);process.exitCode=1}
 }
 // Keep physical deficits visible. A missing sample or an unreported
 // failure must still fail the build.
 for(const [name,r] of Object.entries(data)){
  if(r.seconds!==motion.duration||r.values.some((v,i)=>!v?.every(Number.isFinite)||(!v[0]&&!r.gaps?.[i])))
   throw Error(id+' 轨迹数据缺失或约束无解 '+name)
 }
 writeFileSync(dir+'/easy-'+id+'.json',JSON.stringify(data))
}
