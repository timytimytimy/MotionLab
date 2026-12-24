import init from '../../../../vendor/clarabel/clarabel.mjs'
import {create} from './solver.js'
import basis from './basis.json' with {type:'json'}
async function unpack(data){
 const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0))
 return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
}
async function start(){
 const [engine,optimizer,arm]=await Promise.all([OPENSIM_GZ,CLARABEL_GZ,ARM_GZ].map(unpack))
 await init({module_or_path:optimizer})
 const decoder=new TextDecoder()
 const solver=await create(null,decoder.decode(arm),engine,basis)
 function run(p){
  try{return solver.trial(p)}catch(e){return {error:String(e)}}
 }
 self.onmessage=({data})=>self.postMessage(data.map(([key,p])=>[key,run(p)]))
 self.postMessage('ready')
}
start().catch(e=>self.postMessage({failure:String(e)}))
