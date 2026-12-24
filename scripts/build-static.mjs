import {buildOpenSim} from './build-opensim.mjs'
import {createHash} from 'node:crypto'
import {readFileSync as read, writeFileSync as write, mkdirSync, readdirSync, renameSync, rmSync} from 'node:fs'
// build.mjs owns the existing editor and its content-addressed tables.
process.argv.push('--hosted')
await import('../build.mjs')
const html=read('dist/index.html','utf8')
const pos=html.indexOf('<body><script>')+'<body><script>'.length
const end=html.lastIndexOf('</script>')
if(pos<15||end<=pos)throw Error('Missing client')
const bundle=html.slice(pos,end)
const hash=createHash('sha256').update(bundle).digest('hex').slice(0,16)
rmSync('dist/client',{recursive:true,force:true})
mkdirSync('dist/client',{recursive:true})
for(const name of readdirSync('dist'))if(/\.(json|html)$/.test(name))renameSync('dist/'+name,'dist/client/'+name)
const workerPath=await buildOpenSim()
const squat=await buildOpenSim({entry:'src/motions/squat/wasm/worker.js',model:'spine.osim.gz'})
const shell=html.slice(0,pos-8)+'<script>window.motionLabSolvers={bench:"'+workerPath+'",squat:"'+squat+'"}</script><script src="/studio-'+hash+'.js">'+html.slice(end)
write('dist/client/index.html',shell)
write('dist/client/studio-'+hash+'.js',bundle)
