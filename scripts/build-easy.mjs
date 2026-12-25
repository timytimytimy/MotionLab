import {gunzipSync} from 'node:zlib'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {analyzeTrial} from '../src/simulation/trial.js'
import {compress,trialFor,needsPace,pairFor,complete} from '../src/easy/data.js'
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
 // A reference must use exactly the same clock as its comparison.
 if(Object.values(data).some(needsPace)){
  for(const scene of cases(id)){
   const trial=trialFor(motion,scene,true)
   const table=compress([...analyzeTrial(motion,trial,{level:4,joint:true})])
   console.log(id,scene.id,'paced',table.values.filter(row=>row?.[0]!==1).length)
   data[scene.id].paced=table
  }
 }
 for(const [name,r] of Object.entries(data))for(const [other,ref] of Object.entries(data)){
  const pair=pairFor(r,ref)
  if(!complete(pair.current)||!complete(pair.reference))throw Error(id+' 缺少可比的完整轨迹 '+name+' / '+other)
 }
 writeFileSync(dir+'/easy-'+id+'.json',JSON.stringify(data))
}
