import {gunzipSync} from 'node:zlib'
import {paletteCSS} from './src/render/palette.js'
import {build} from 'esbuild'
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync,existsSync,readdirSync,mkdirSync,rmSync} from 'node:fs'
import {pathToFileURL} from 'node:url'
import {validId,defineMotion} from './src/core/motion.js'
const read=file=>readFileSync(file,'utf8')
const escape=text=>text.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const {defaultMotion}=JSON.parse(read('package.json'))
const root='src/motions',packages=[]
for(const entry of readdirSync(root,{withFileTypes:true})){
  if(!entry.isDirectory()||entry.name.startsWith('.'))continue
  const id=entry.name,dir=root+'/'+id
  if(!validId(id))throw Error('无效目录 '+id)
  const m=defineMotion((await import(pathToFileURL(dir+'/index.js'))).default)
  if(m.id!==id)throw Error('动作 ID 与目录名不一致 '+id)
  packages.push({m,dir})
}
const home=packages.find(p=>p.m.id===defaultMotion)
if(!home)throw Error('缺少默认动作 '+defaultMotion)

const page=read('src/page.html')
const [head,body]=page.split('<body>')
const template=body.split('<script>')[0].replace('THREE_LICENSE',()=>escape(read('assets/THREE-LICENSE.txt')))
const imports=["import {run} from './src/presentation/runtime.js'"]
const registry=packages.map(({m,dir},i)=>{
  const layout=m.display?.layout
  if(layout && !validId(layout))throw Error('无效公共布局 '+layout)
  const locate=file=>{
    const local=dir+'/'+file,shared='src/families/'+layout+'/'+file
    return existsSync(local)?local:layout&&existsSync(shared)?shared:null
  }
  const has=file=>!!locate(file)
  const optional=file=>has(file)?read(locate(file)):''
  imports.push("import motion"+i+" from './"+dir+"/index.js'")
  if(has('editor.js'))imports.push("import {mount as mount"+i+"} from './"+locate('editor.js')+"'")
  if(has('equipment.js'))imports.push("import {createEquipment as gear"+i+"} from './"+locate('equipment.js')+"'")
  const image=dir+'/thumbnail.webp'
  const thumbnail=existsSync(image)?'thumbnail'+i:'null'
  if(existsSync(image))imports.push("import thumbnail"+i+" from './"+image+"'")
  const menu=packages.length===1?'<strong>'+escape(m.name)+'</strong>':
    '<select id="motionMenu" aria-label="切换动作">'+packages.map(({m:item})=>
      '<option value="'+item.id+'"'+(item.id===m.id?' selected':'')+'>'+escape(item.name)+'</option>'
    ).join('')+'</select>'
  const slots={menu,name:escape(m.name),duration:m.duration.toFixed(2)}
  for(const slot of ['stage','sidebar','analysis','guide','dialogs'])slots[slot]=optional(slot+'.html')
  let css=optional('style.css')
  slots.inspector=''
  if(m.display?.inspector||m.display?.stageControls)
    slots.stage+=read('src/presentation/stage-controls.html').replace('{{layerOptions}}',()=>optional('layer-options.html'))
  if(m.display?.inspector){
    const shared=file=>read('src/presentation/'+file)
    slots.inspector=shared('inspector.html').replace('{{experiment}}',()=>optional('experiment.html'))
    css+='\n'+shared('inspector.css')
  }
  if(m.display?.customChart||m.display?.metrics?.some(x=>x.curve)){
    const chart=read('src/presentation/chart.html')
    slots.analysis+=chart+'<template id="tensionTemplate">'+chart+'</template>'
    css=read('src/presentation/chart.css')+'\n'+css
  }
  if(m.display?.parts){
    slots.analysis=read('src/presentation/direct.html')+slots.analysis
    slots.stage+='<div id="pins" aria-label="'+escape(m.name)+'控制点"></div><div id="dragValue" hidden></div>'
    css=read('src/presentation/direct.css')+'\n'+css
  }
  const html=template.replace(/{{(\w+)}}/g,(_,key)=>slots[key])
  if(!m.display)for(const f of m.fields)if(!html.includes('id="'+f.group+'Fields"'))throw Error('缺少分组 '+f.group+'Fields')
  return '{motion:motion'+i+',thumbnail:'+thumbnail+',html:'+JSON.stringify(html)+',css:'+JSON.stringify(css)+
    (has('editor.js')?',mount:mount'+i:'')+(has('equipment.js')?',equipment:gear'+i:'')+'}'
})
const contents=imports.join('\n')+'\nrun(['+registry.join(',')+'],'+JSON.stringify(defaultMotion)+')'
// Offline builds remain self-contained. Hosted builds can request large
// optional tables by content hash. No knowledge of a specific motion here.
const assets=new Map()
const hosted=process.argv.includes('--hosted')
const externalAssets={name:'motion-assets',setup(builder){
  builder.onLoad({filter:/\/MotionLab-Portrait-V2\.glb$/},({path})=>{
    const bytes=readFileSync(path)
    const name='portrait-'+createHash('sha256').update(bytes).digest('hex').slice(0,20)+'.glb'
    assets.set(name,bytes)
    return {contents:JSON.stringify('./'+name),loader:'json'}
  })
  builder.onLoad({filter:/\/thumbnail\.webp$/},({path})=>{
    const bytes=readFileSync(path)
    const name='thumb-'+createHash('sha256').update(bytes).digest('hex').slice(0,20)+'.webp'
    assets.set(name,bytes)
    return {contents:JSON.stringify('./'+name),loader:'json'}
  })
  builder.onLoad({filter:/\.atlas\.json$/},({path})=>{
    const bytes=readFileSync(path)
    const name='atlas-'+createHash('sha256').update(bytes).digest('hex').slice(0,20)+'.json'
    assets.set(name,bytes)
    return {contents:JSON.stringify('./'+name),loader:'json'}
  })
}}
const bundle=await build({
  define:{STATIC_WASM:process.argv.includes('--split-clarabel')?'globalThis.motionLabClarabel':JSON.stringify(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')).toString('base64')),'import.meta.url':'self.location.href'},
  external:['node:*','module','fs','path','url'],
  metafile:true,plugins:hosted?[externalAssets]:[],
  stdin:{contents,resolveDir:process.cwd()},loader:{'.mp3':'binary','.glb':'binary','.webp':'dataurl'},bundle:true,
  minify:true,write:false,format:'iife',target:'es2020',charset:'utf8',legalComments:'none'
})
// A Worker import must never pull an optional runtime into the main bundle.
for(const path of Object.keys(bundle.metafile.inputs)){
  if(/^(node_modules\/@mujoco|packages\/backend-mujoco|vendor\/opensim|packages\/adapter-opensim)\//.test(path))throw Error('Optional backend leaked into Studio: '+path)
}
const script=bundle.outputFiles[0].text.replace(/<\/script/gi,'<\\/script')
const index=head.replace('{{name}}',()=>escape(home.m.name)).replace('/*STYLE*/',()=>paletteCSS()+read('src/style.css')+read('src/presentation/theme.css')+read('src/easy/easy.css'))+
  '<body><script>'+script.replace(/[ \t]+$/gm,'')+'</script></body></html>'
const outputs=new Map([['index.html',index]])
// Preserve previous filenames as small offline links, keeping the model in index.html once.
for(const {m} of packages){
  if(m.id===defaultMotion)continue
  const url='./index.html#motion='+m.id
  outputs.set(m.id+'.html','<!doctype html><!-- motionlab-generated --><meta charset="utf-8"><title>'+
    escape(m.name)+'</title><a href="'+url+'">'+escape(m.name)+'</a><script>location.replace("'+url+'")</script>')
}
mkdirSync('dist',{recursive:true})
for(const [name,bytes] of assets)writeFileSync('dist/'+name,bytes)
for(const [file,html] of outputs){
  writeFileSync('dist/'+file,html)
  console.log('Built dist/'+file)
}
for(const file of readdirSync('dist')){
  if(/^(atlas-[0-9a-f]{20}\.json|portrait-[0-9a-f]{20}\.glb|thumb-[0-9a-f]{20}\.webp)$/.test(file)&&!assets.has(file))rmSync('dist/'+file)
  if(!outputs.has(file)&&/^[a-z][a-z0-9-]*\.html$/.test(file)&&
    read('dist/'+file).includes('<!-- motionlab-generated -->'))rmSync('dist/'+file)
}
