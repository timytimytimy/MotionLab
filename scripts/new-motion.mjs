import {copyFileSync,readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {validId} from '../src/core/motion.js'

const [id,name='屈肘示例']=process.argv.slice(2)
if(!validId(id)||id==='index'||!name.trim())throw Error('用法 npm run new:motion -- my-curl "我的动作"')

// Keep one runnable example. Copy only its entry point and help, never local artifacts.
const example='src/motions/elbow-demo'
const dir='src/motions/'+id
let source=readFileSync(example+'/index.js','utf8')
for(const [marker,value] of [["const id='elbow-demo'",'const id='+JSON.stringify(id)],
                              ["name:'屈肘示例'",'name:'+JSON.stringify(name)]]){
  if(source.split(marker).length!==2)throw Error('屈肘示例结构已变化，请同步更新生成器')
  source=source.replace(marker,()=>value)
}
mkdirSync(dir) // fail on duplicate; never overwrite a package
writeFileSync(dir+'/index.js',source)
copyFileSync(example+'/guide.html',dir+'/guide.html')
console.log('已生成 '+dir+'，运行 npm run build 自动注册。示例默认演示屈肘。')
