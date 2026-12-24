import {build} from 'esbuild'
import {readFileSync,writeFileSync,copyFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
const path='vendor/opensim/'
const blob=name=>JSON.stringify(readFileSync(path+name).toString('base64'))
export async function buildOpenSim({entry='src/motions/bench/wasm/worker.js',model='bench.osim.gz'}={}){
 const b=await build({entryPoints:[entry],bundle:true,
   platform:'browser',format:'iife',target:'es2020',minify:true,write:false,
   define:{'import.meta.url':'self.location.href',OPENSIM_GZ:blob('opensim.wasm.gz'),
     CLARABEL_GZ:JSON.stringify(readFileSync('vendor/clarabel/clarabel.wasm.gz').toString('base64')),MODEL_GZ:blob(model),ARM_GZ:blob('bench.osim.gz')},
   external:['node:*','module','fs','path','url']})
 const bytes=b.outputFiles[0].contents
 const name='opensim-'+createHash('sha256').update(bytes).digest('hex').slice(0,16)+'.js'
 writeFileSync('dist/client/'+name,bytes)
 copyFileSync(path+'NOTICE.txt','dist/client/opensim-notices.txt')
 return '/'+name
}
