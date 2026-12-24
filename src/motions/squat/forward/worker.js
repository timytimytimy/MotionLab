import {forwardExperiment} from '../../../simulation/forward.js'
import {connectInverse} from '../../../biomechanics/human/inverse.js'
import {run} from './run.js'
import init from '@mujoco/mujoco'
import {createTrial} from './solve.js'
import {freeSquat} from '../free.js'
import {position as V} from '../geometry.js'

async function unpack(data){
 const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0))
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))
 return new Uint8Array(await new Response(stream).arrayBuffer())
}
async function boot(){
 const [wasmBinary,bytes]=await Promise.all([unpack(MUJOCO_GZ),unpack(CLARABEL_GZ)])
 const mj=await init({wasmBinary})
 connectInverse(bytes)
 return {mj,solve:createTrial(mj,bytes)}
}

// Re-run the light model with the identical seed, without a second muscle solve.
function reference(g){
 const {A,K,H,hip,bar,pitch,control,body,loss}=g
 const rack=control.neutral.rack
 const initial={legs:{l:{A:V(...A),K:V(...K),H:V(...H)}},pitch,bar:V(...bar),hip:V(...hip),
  contact:{body:body.map(([m,p])=>[m,V(...p)])}}
 return [...freeSquat({rack,grip:rack==='high'?76:82},initial,{canCouple:true},null,.002,loss,true)]
}
let ready
self.onmessage=async({data})=>{
 try{
  ready??=boot()
  const {mj,solve}=await ready
  if(data.forward){self.postMessage(forwardExperiment(mj,data.forward));return}
  const result=solve(data)
  if(data.support){
   const rigid=run(mj,{...data,support:null})
   result.reference=rigid.map(r=>({ms:r.ms,bar:(r.bar[2]-rigid[0].bar[2])*1000}))
  }else result.reference=reference(data)
  self.postMessage(result)
 }catch(e){self.postMessage({error:e.message??String(e)})}
}
