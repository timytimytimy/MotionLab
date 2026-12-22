import {writeFileSync} from 'node:fs'
import {optimize} from './search.js'

const args=process.argv.slice(2)
if(args.some(a=>a!=='--full' && a!=='--write'))throw Error('使用 --full 或 --full --write')
const mode=args.includes('--full')?'full':'fast'
if(args.includes('--write') && mode!=='full')throw Error('仅全量校验后可更新发布预设')
const result=optimize({mode})
const {grid,...stats}=result
console.log(mode,stats)
if(args.includes('--write')){
  writeFileSync(new URL('./optimum.json',import.meta.url),JSON.stringify(result,null,2)+'\n')
}
