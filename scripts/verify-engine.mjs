import {execFileSync} from 'node:child_process'
import {mkdtempSync,copyFileSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,resolve} from 'node:path'
const cwd=mkdtempSync(join(tmpdir(),'motionlab-engine-'))
try{
 const run=(exe,args)=>execFileSync(exe,args,{cwd,stdio:'inherit'})
 const name=execFileSync('npm',['pack',resolve('packages/engine'),'--silent','--offline','--ignore-scripts'],{cwd,encoding:'utf8'}).trim()
 run('npm',['install','--offline','--ignore-scripts','--no-audit','--no-fund','./'+name])
 copyFileSync('experiments/e1/two-link.mjs',join(cwd,'two-link.mjs'))
 run(process.execPath,['two-link.mjs'])
 run(process.execPath,['--input-type=module','-e',`
  import {Worker} from 'node:worker_threads'
  import {once} from 'node:events'
  const w=new Worker(new URL('./two-link.mjs',import.meta.url),{execArgv:[]})
  if((await once(w,'exit'))[0])throw Error('Worker failed')
 `])
}finally{rmSync(cwd,{recursive:true,force:true})}
