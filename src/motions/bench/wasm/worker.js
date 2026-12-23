import init from '../../../../vendor/opensim/clarabel.mjs'
import {makeOpenSim} from './solver.js'
import {queries} from '../solve-queries.js'

// Binary payloads are packed into the content-addressed worker, never the main UI.
async function unpack(data){
  const bytes=Uint8Array.from(atob(data),c=>c.charCodeAt(0))
  return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
}
async function boot(){
  const [engine,optimizer,model]=await Promise.all([OPENSIM_GZ,CLARABEL_GZ,MODEL_GZ].map(unpack))
  await init({module_or_path:optimizer})
  const solve=await makeOpenSim(new TextDecoder().decode(model),()=>{},engine)
  const paths=new Map()
  self.onmessage=({data:{id,key,p,index,knot,steps}})=>{
    try{
      const started=performance.now()
      let query
      if(index!=null)query=queries(p,1,index).current
      else{
        if(!paths.has(key)){
          if(paths.size>=4)paths.delete(paths.keys().next().value)
          paths.set(key,queries(p,steps).queries)
        }
        query=paths.get(key)[knot]
      }
      const r=solve({query})
      if(!r.y&&!['unreachable','infeasible','primal_infeasible','offset range'].includes(r.error))
        throw Error('OpenSim '+r.error)
      const row=r.y?[...r.y,r.elbow,r.lower,r.gh]:null
      self.postMessage({id,row,ms:performance.now()-started})
    }catch(error){self.postMessage({id,error:String(error)})}
  }
  self.postMessage({ready:true})
}
boot().catch(error=>self.postMessage({error:String(error)}))
