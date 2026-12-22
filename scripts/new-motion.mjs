import {cpSync,readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {validId} from '../src/core/motion.js'
const [id,name='屈肘示例']=process.argv.slice(2)
if(!validId(id)||id==='index'||!name.trim())throw Error('用法 npm run new:motion -- elbow-demo "屈肘示例"')
const dir='src/motions/'+id
mkdirSync(dir) // fail on duplicate; never overwrite a package
cpSync('templates/motion',dir,{recursive:true})
const file=dir+'/index.js'
writeFileSync(file,readFileSync(file,'utf8').replace("const id='elbow-demo'",()=> 'const id='+JSON.stringify(id))
  .replace("name:'屈肘示例'",()=> 'name:'+JSON.stringify(name)))
console.log('已生成 '+dir+'，运行 npm run build 自动注册。示例默认演示屈肘。')
