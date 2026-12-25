import {build} from 'esbuild'
import {gunzipSync} from 'node:zlib'
import {existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {readFileSync as read, writeFileSync as write, mkdirSync, readdirSync, renameSync, rmSync} from 'node:fs'
// build.mjs owns the existing editor and its content-addressed tables.
process.argv.push('--hosted','--split-clarabel')
await import('../build.mjs')
const html=read('dist/index.html','utf8')
const pos=html.indexOf('<body><script>')+'<body><script>'.length
const end=html.lastIndexOf('</script>')
if(pos<15||end<=pos)throw Error('Missing client')
const bundle=html.slice(pos,end)
const hash=createHash('sha256').update(bundle).digest('hex').slice(0,16)
rmSync('dist/client',{recursive:true,force:true})
mkdirSync('dist/client',{recursive:true})
for(const name of readdirSync('dist'))if(/\.(json|html|webp|glb)$/.test(name))renameSync('dist/'+name,'dist/client/'+name)
const base=process.argv.includes('--without-opensim')
const full=process.argv.includes('--with-opensim')
let workers='{}'
if(!base&&(full||existsSync('vendor/opensim/osim.mjs'))){
 const {buildOpenSim}=await import('./build-opensim.mjs')
 const workerPath=await buildOpenSim()
 const squat=await buildOpenSim({entry:'src/motions/squat/wasm/worker.js',model:'spine.osim.gz'})
 workers='{bench:"'+workerPath+'",squat:"'+squat+'"}'
}
if(!process.argv.includes('--without-mujoco')&&(process.argv.includes('--with-mujoco')||existsSync('node_modules/@mujoco/mujoco/mujoco.wasm'))){
 const {buildMuJoCo}=await import('./build-mujoco.mjs')
 const path=await buildMuJoCo()
 workers=workers.slice(0,-1)+(workers==='{}'?'':',')+'mujoco:"'+path+'"}'
}
// Keep the hosted entry below the per-file limit. Workers are isolated
// contexts and continue to embed their own bytes. Offline builds are unchanged.
const clarabel=gunzipSync(read('vendor/clarabel/clarabel.wasm.gz')).toString('base64')
const bootstrap='globalThis.motionLabClarabel='+JSON.stringify(clarabel)+';'
const kernel='clarabel-'+createHash('sha256').update(bootstrap).digest('hex').slice(0,16)+'.js'
write('dist/client/'+kernel,bootstrap)
const trial=(await build({entryPoints:['src/simulation/trial-worker.js'],bundle:true,format:'iife',
 platform:'browser',target:'es2020',minify:true,write:false,define:{'import.meta.url':'self.location.href',
 STATIC_WASM:JSON.stringify(clarabel)}})).outputFiles[0].contents
const name='trial-'+createHash('sha256').update(trial).digest('hex').slice(0,16)+'.js'
write('dist/client/'+name,trial)
workers=workers.slice(0,-1)+(workers==='{}'?'':',')+'trial:"/'+name+'"}'
console.log('Local workers',workers)
// Resolve the fixed Easy scenarios at build time. Offline builds can solve locally.
const easy={}
if(full){
 const {library}=await import('../src/easy/scenarios.js')
 const {execFileSync}=await import('node:child_process')
 const dir=process.env.EASY_OUTPUT??'dist/client'
 for(const id of Object.keys(library)){
  const path=dir+'/easy-'+id+'.json'
  if(!process.env.EASY_OUTPUT)execFileSync(process.execPath,['scripts/build-easy.mjs',id],{stdio:'inherit'})
  const bytes=read(path)
  const file='easy-'+id+'-'+createHash('sha256').update(bytes).digest('hex').slice(0,16)+'.json'
  write('dist/client/'+file,bytes)
  if(dir==='dist/client')rmSync(path)
  easy[id]='/'+file
 }
}
const shell=html.slice(0,pos-8)+'<script>window.motionLabEasy='+JSON.stringify(easy)+';window.motionLabSolvers='+workers+'</script><script src="/'+kernel+'"></script><script src="/studio-'+hash+'.js">'+html.slice(end)
write('dist/client/index.html',shell)
write('dist/client/studio-'+hash+'.js',bundle)

for(const file of readdirSync('dist/client')){
 if(read('dist/client/'+file).length>25*1024*1024)throw Error('Site file exceeds 25 MiB: '+file)
}
