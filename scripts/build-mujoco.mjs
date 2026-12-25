import {build} from 'esbuild'
import {readFileSync as read,writeFileSync as write} from 'node:fs'
import {createHash} from 'node:crypto'
import {gzipSync} from 'node:zlib'

export async function buildMuJoCo(){
 const binary=read(new URL(import.meta.resolve('@mujoco/mujoco/mujoco.wasm')))
 const digest=b=>createHash('sha256').update(b).digest('hex')
 if(digest(binary)!=='669b7978dacb5b958e9dcacf5fd4b89993538122179dec818dbee8afd436f44a')
  throw Error('MuJoCo binary changed. Repeat E2 validation.')
 const {outputFiles}=await build({entryPoints:['src/motions/squat/forward/worker.js'],
  bundle:true,format:'iife',platform:'browser',target:'es2020',minify:true,write:false,
  external:['node:*','module','fs','path','url'],
  define:{'import.meta.url':'self.location.href',
   MUJOCO_GZ:JSON.stringify(gzipSync(binary,{level:9}).toString('base64')),
   CLARABEL_GZ:JSON.stringify(read('vendor/clarabel/clarabel.wasm.gz').toString('base64'))}})
 const bytes=outputFiles[0].contents
 const name='mujoco-'+digest(bytes).slice(0,16)+'.js'
 write('dist/client/'+name,bytes)
 write('dist/client/mujoco-notices.txt',['NOTICE.txt','LICENSE','LICENSES_THIRD_PARTY.md'].map(n=>read('vendor/mujoco/'+n,'utf8')).join('\n'))
 return '/'+name
}
