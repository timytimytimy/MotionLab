import init from '../../../../vendor/opensim/clarabel.mjs'
import {create} from './solver.js'
import spec from '../../bench/wasm/model.json' with {type:'json'}
import groups from '../groups.json' with {type:'json'}
async function unpack(data){
 const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0))
 return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
}
async function start(){
 const [engine,optimizer,spine,arm]=await Promise.all([OPENSIM_GZ,CLARABEL_GZ,MODEL_GZ,ARM_GZ].map(unpack))
 await init({module_or_path:optimizer})
 const decoder=new TextDecoder()
 const solver=await create(decoder.decode(spine),decoder.decode(arm),engine)
 const armGroups=groups.slice(5).map(([,,names])=>spec.muscles.flatMap((m,i)=>names.split(' ').some(n=>m.startsWith(n))?[i]:[]))
 function run(p){
  if(p.trial){
   try{return solver.trial(p)}catch(e){return {error:String(e)}}
  }
  const link=p.coupled?solver.coupled(p):null
  if(link?.error)return {error:link.error}
  const core=link?.core??solver.trunk(p),f=core.forces
  if(link)p={...p,hand:link.load.hand,patch:link.load.back*p.share/2}
  const arm=p.shoulder?solver.arms(p):{}
  return {link:link?{air:link.air,load:link.load}:null,core:f?[f.longissimus+f.iliocostalis,f.ql,f.rectus,f.int_obl,f.ext_obl,f.multifidus]:null,
    arm:arm.y?armGroups.map(g=>g.reduce((a,i)=>a+arm.y[i],0)):null,error:core.error||arm.error}
 }
 self.onmessage=({data})=>self.postMessage(data.map(([key,p])=>[key,run(p)]))
 self.postMessage('ready')
}
start().catch(e=>self.postMessage({failure:String(e)}))
