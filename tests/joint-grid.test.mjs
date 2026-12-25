import {test} from 'node:test'
import assert from 'node:assert/strict'
import bench from '../src/motions/bench/index.js'
import {sample,regions,maxima,total} from '../src/motions/bench/tension.js'
import {strengthForRatio,ratios} from '../src/motions/bench/capacity.js'
import {colorsFor} from '../src/motions/bench/heat-panel.js'
import {estimate,trajectory} from '../src/motions/bench/comparison.js'
import {quickFields} from '../src/core/descriptors.js'
import {combinations,phases,retractions,dimensions} from '../src/motions/bench/grid-spec.js'
import {gridSource} from '../src/motions/bench/grid-source.js'
import {jointData,jointRecord} from '../src/motions/bench/joint-atlas.js'
import {solutionAt} from '../src/motions/bench/strength-atlas.js'

const model=bench.createModel()
const options={model,side:'l',supported:true,kg:100,level:2,shift:-5,strength:strengthForRatio(1)}
function setup(grip,flare,palm,touch,stop){
  const p={...bench.makePreset('optimal'),grip,touch,stop}
  for(const side of ['l','r'])Object.assign(p[side],{flare,palm})
  return p
}
const at=(p,t,opts={})=>estimate(p,t,{...options,...opts}).heat

test('对比面板每个快捷参数的全范围都落在联合采样范围内',()=>{
  const sliders=new Map(quickFields(bench).map(f=>[f.key,f]))
  const keys=['grip','flare','palm','touch','stop']
  assert.deepEqual([...sliders.keys()].sort(),[...keys,'retract','travel'].sort())
  keys.forEach((k,i)=>{
    const {min,max}=sliders.get(k)
    assert.ok(min>=dimensions[i][0] && max<=dimensions[i].at(-1),k)
  })
  const bottom=sliders.get('retract'),travel=sliders.get('travel')
  assert.ok(bottom.min-travel.max>=retractions[0] && bottom.max<=retractions.at(-1))
  for(const [key,{min,max,step}] of sliders){
    const p=setup(72,59,20,12,5)
    for(let v=min;v<=max;v+=step){
      if(key in p)p[key]=v
      else p.r[key]=p.l[key]=v
      for(const t of [.51,.78,1]){
        const frame=at(p,t)
        assert.ok(frame.values||frame.limited||frame.unreachable,key+' '+v+' '+frame.error)
      }
    }
  }
})

test('59° 开肘和 16 cm 落点可同时调节，曲线与渲染帧使用同一份张力',()=>{
  for(const touch of [9,16,12]){
    const p=setup(76,59,19,touch,0)
    const live=trajectory(p,'2',options)
    assert.equal(live.length,201)
    assert.ok(live.every(Number.isFinite))
    for(let i=0;i<=200;i+=10){
      const frame=model.solve(p,i/200,{massKg:100})
      const v=sample(p,frame,100,2,-5,options.strength)
      assert.equal(v.sums[2],live[i])
      assert.ok(v.interpolated)
      assert.equal(v.values.length,33)
      assert.ok(Number.isInteger(colorsFor(v).pectoralis_minor))
    }
  }
})

test('七项联调保留双侧约束、力量上限、动态前伸与锁定端',()=>{
  const p=setup(72,69,15,12,4)
  const before=structuredClone(p)
  const b=at(p,.82)
  assert.ok(b.sums.every(v=>v>=0 && Number.isFinite(v)))
  assert.deepEqual(at(p,0).sums,at(p,1).sums)
  assert.ok(at(p,.82,{level:3}).error)
  assert.ok(at(p,.82,{shift:0}).error)
  assert.deepEqual(p,before)
  for(const side of ['l','r'])Object.assign(p[side],{retract:-10,travel:10})
  const top=at(p,1,{strength:strengthForRatio(2)})
  assert.ok(top.values.every(Number.isFinite))
  p.r.flare++
  assert.match(at(p,.82).error,/对称/)
  const weak=at(setup(76,55,19,23,0),.51,{strength:strengthForRatio(.8)})
  assert.ok(weak.limited)
  assert.equal(weak.values,undefined)
  const near=at(setup(80,73,28,14,3),.98)
  assert.equal(near.error,undefined)
  assert.equal(near.matchedStrength,strengthForRatio(1.2))
  assert.ok(near.values.every(Number.isFinite))
  const explicit=at(setup(80,73,28,14,3),.98,{strength:strengthForRatio(1.2)})
  assert.deepEqual(near.values,explicit.values)
})

test('含不可达节点时张力和着色留空，力矩继续计算，不把无解标为力量不足',()=>{
  const p=setup(46,35,0,9,0)
  const x=estimate(p,.51,options)
  assert.ok(x.heat.unreachable)
  assert.ok(!x.heat.limited)
  assert.deepEqual(colorsFor(x.heat),{})
  assert.ok(Number.isFinite(x.torque.S))
  assert.ok(at(p,.82).values)
})

test('联合网格逐点核对状态和力量档，最高档前不越过可行边界',()=>{
  let count=0,missing=0
  for(const key of combinations()){
    assert.equal(jointData.prepare([[key[0],1]],[[key[1],1]]),undefined)
    for(const phase of phases)for(const r of retractions){
      const coords=[...key,0,100,2,phase]
      const record=jointRecord(coords,r)
      count++
      if(record===null){missing++;continue}
      assert.ok(Number.isFinite(record.need)&&record.need>=0)
      for(const ratio of ratios){
        const scale=strengthForRatio(ratio)
        const sol=solutionAt(record,scale)
        assert.equal(!!sol,record.need<=scale)
      }
      for(const {row} of record.options){
        for(let i=0;i<regions.length;i++)assert.ok(total(row,regions[i][1])<=maxima[i])
      }
    }
  }
  assert.equal(count,68040)
  assert.ok(missing>0 && missing<count/10)
})

test('插值结果的 33 束分别等于相邻开肘与落点的双线性加权',()=>{
  const read=(angle,touch)=>at(setup(76,angle,19,touch,0),.82).values
  const v=read(59,13)
  const bounds=[[55,9,.6*3/7],[55,16,.6*4/7],[65,9,.4*3/7],[65,16,.4*4/7]]
    .map(([a,t,w])=>[read(a,t),w])
  for(let i=0;i<v.length;i++)assert.ok(Math.abs(v[i]-bounds.reduce((s,[arr,w])=>s+arr[i]*w,0))<1e-7)
})
test('站点按握距和开肘分块，重复请求合并，离开动作后不再刷新，失败不伪造数据',async()=>{
  const block=jointData.get('76_55')
  let loads=0,draws=0
  const {promise,resolve}=Promise.withResolvers()
  const source=gridSource({'76_55':'one','76_65':'two'},async url=>{
    loads++
    if(url==='two')throw Error('offline')
    return promise
  })
  const controller=new AbortController()
  source.subscribe(()=>draws++,controller.signal)
  const pair=()=>source.prepare([[76,1]],[[55,1]])
  assert.ok(pair().pending && pair().pending)
  assert.equal(loads,1)
  resolve(block)
  await new Promise(done=>setImmediate(done))
  assert.equal(draws,1)
  assert.equal(pair(),undefined)
  assert.equal(source.get('76_55'),block)
  assert.equal(source.revision,1)
  controller.abort()
  source.prepare([[76,1]],[[65,1]])
  await new Promise(done=>setImmediate(done))
  assert.ok(source.prepare([[76,1]],[[65,1]]).failed)
  assert.equal(draws,1)
  assert.equal(loads,2)
  assert.equal(source.get('76_65'),undefined)
})
