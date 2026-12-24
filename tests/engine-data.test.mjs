import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import manifest from '../experiments/e1/resources.json' with {type:'json'}

test('核对人体参数、优化器与可选运行库的来源清单',()=>{
 for(const {path,sha256,optional} of manifest.files){
  if(optional&&!existsSync(path))continue
  assert.equal(createHash('sha256').update(readFileSync(path)).digest('hex'),sha256,path)
 }
})
