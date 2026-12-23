import test from 'node:test'
import assert from 'node:assert/strict'
import {search} from '../src/biomechanics/search.js'
import {optimize} from '../src/motions/bench/search.js'
import released from '../src/motions/bench/optimum.json' with {type:'json'}

test('通用搜索保留端点、去重、区分不同目标和无解情况',()=>{
  const visited=new Set()
  const config={axes:{x:{min:0,max:11,step:4}},seeds:2,rounds:2,
    evaluate:({x})=>{
      assert.ok(!visited.has(x))
      visited.add(x)
      return {x}
    },
    objectives:{min:c=>[Math.abs(c.x-7)],max:c=>[-c.x],none:()=>null}}
  const r=search(config)
  assert.deepEqual(r.winners,{min:{x:7},max:{x:11},none:null})
  assert.equal(r.total,visited.size)
  assert.throws(()=>search({...config,axes:{x:{min:0,max:10,step:0}}}))
})
test('快速搜索与发布的三组参数一致，候选数少于全量的 3%',()=>{
  const fast=optimize()
  assert.equal(fast.coarseCount,30400)
  assert.ok(fast.total<released.total*.03)
  for (const key of ['best','greedy','reference'])assert.deepEqual(fast[key],released[key])
})
test('全量搜索逐项复现 v0.9 发布结果',()=>{
  assert.deepEqual(optimize({mode:'full'}),released)
})
