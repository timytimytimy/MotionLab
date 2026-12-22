import { build } from 'esbuild'
import { readFileSync,writeFileSync,existsSync,readdirSync,mkdirSync,rmSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { validId,defineMotion } from './src/core/motion.js'
const read=file=>readFileSync(file,'utf8')
const escape=value=>value.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const {defaultMotion}=JSON.parse(read('package.json'))
const root='src/motions'
const list=[]
for(const entry of readdirSync(root,{withFileTypes:true})){
  if(!entry.isDirectory()||entry.name.startsWith('.'))continue
  const id=entry.name
  if(!validId(id))throw Error('无效目录 '+id)
  const dir=root+'/'+id
  const m=defineMotion((await import(pathToFileURL(dir+'/index.js'))).default)
  if(m.id!==id)throw Error('动作 ID 与目录名不一致 '+id)
  list.push({m,dir,file:id===defaultMotion?'index.html':id+'.html'})
}
if(!list.some(p=>p.m.id===defaultMotion))throw Error('缺少默认动作 '+defaultMotion)
const outputs=[]
for(const {m,dir,file} of list){
  const optional=f=>existsSync(dir+'/'+f)?read(dir+'/'+f):''
  const menu=list.length===1?'<strong>'+escape(m.name)+'</strong>':
    '<select id="motionMenu" aria-label="切换动作">'+list.map(item=>
      '<option value="./'+item.file+'"'+(item.m.id===m.id?' selected':'')+'>'+escape(item.m.name)+'</option>'
    ).join('')+'</select>'
  const slots={menu,name:escape(m.name),duration:m.duration.toFixed(2)}
  for(const slot of ['stage','sidebar','analysis','guide','dialogs'])slots[slot]=optional(slot+'.html')
  const bundle=await build({
    stdin:{contents:`import {start} from './src/main.js'
      import motion from './${dir}/index.js'
      import {mount} from './${dir}/editor.js'
      start(motion,mount)`,resolveDir:process.cwd()},
    loader:{'.glb':'binary'},bundle:true,minify:true,write:false,format:'iife',target:'es2020',legalComments:'none'
  })
  const html=read('src/page.html').replace(/{{(\w+)}}/g,(_,key)=>slots[key])
    .replace('/*STYLE*/',()=>read('src/style.css')+'\n'+optional('style.css'))
    .replace('THREE_LICENSE',()=>read('assets/THREE-LICENSE.txt'))
    .replace('/*SCRIPT*/',()=>bundle.outputFiles[0].text.replaceAll('</script','<\\/script'))
  for(const f of m.fields)if(!html.includes('id="'+f.group+'Fields"'))throw Error('缺少分组 '+f.group+'Fields')
  outputs.push({file,html})
}
mkdirSync('dist',{recursive:true})
for(const {file,html} of outputs){
  writeFileSync('dist/'+file,html)
  console.log('Built dist/'+file)
}
// Drop retired generated pages only, never unrelated static files.
for(const file of readdirSync('dist')){
  if(!outputs.some(o=>o.file===file)&&/^[a-z][a-z0-9-]*\.html$/.test(file)&&
    read('dist/'+file).includes('<!-- motionlab-generated -->'))rmSync('dist/'+file)
}
