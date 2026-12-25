import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync,readdirSync} from 'node:fs'
import {defineMotion} from '../src/core/motion.js'
import {quickFields} from '../src/core/descriptors.js'
import {axisValues,setQuickField} from '../src/presentation/inspector.js'
import bench from '../src/motions/bench/index.js'
import squat from '../src/motions/squat/index.js'
import pull from '../src/motions/deadlift/index.js'
import sumo from '../src/motions/sumo-deadlift/index.js'

const lower=[squat,pull,sumo]
test('四个动作共用负荷对比和编辑模板，不在动作包维护副本',()=>{
  for(const m of [bench,...lower]){
    assert.ok(m.display.inspector&&m.display.parts&&m.display.customChart)
    assert.ok(quickFields(m).length)
  }
  for(const root of ['src/motions','src/families']){
    for(const f of readdirSync(root,{recursive:true}).filter(f=>f.endsWith('.html'))){
      assert.doesNotMatch(readFileSync(root+'/'+f,'utf8'),/id="(loadsPanel|quickAxis|axisRange|deltaToggle|editMode|legForces|muscleRows|jointRows|layerPanel|directTop)"/,f)
    }
  }
})
test('肌群分组覆盖每个已建模肌群一次，硬拉默认展开髋、大腿和腰腹',()=>{
  for(const m of lower){
    const {regions}=m.display.inspector
    assert.deepEqual(regions.flatMap(r=>r.keys).sort(),m.display.muscles.map(g=>g.id).sort())
    assert.equal(regions.flatMap(r=>r.keys).length,m.id==='squat'?47:56)
    assert.equal(regions.find(r=>r.label.includes('上背')).keys.length,7)
    if(m.display.pull)assert.deepEqual(regions.filter(r=>r.expanded).map(r=>r.keys[0]),['glute','quad','erector_spinae'])
    for(const keys of [['glute'],['glute','glute'],['unknown']])
      assert.throws(()=>defineMotion({...m,display:{...m.display,inspector:{regions:[{keys,label:'测试'}]}}}),/肌群/)
  }
})
test('快捷编辑和精调读取同一份参数，杠位选项与开肘双侧映射可用',()=>{
  const params=squat.makePreset('high')
  const fields=quickFields(squat)
  assert.equal(fields.length,8)
  const shin=fields.find(f=>f.key==='shin'),rack=fields.find(f=>f.key==='rack')
  assert.equal(axisValues(shin,params).value,36)
  params.shin=37
  assert.equal(axisValues(shin,params).label,'37°')
  setQuickField(shin,params,32)
  setQuickField(rack,params,'low')
  assert.equal(axisValues(rack,params).label,'低杠')
  assert.equal(squat.validate({parameters:params}).shin,32)
  const pose=bench.makePreset(bench.initial)
  setQuickField(quickFields(bench).find(f=>f.key==='flare'),pose,57)
  assert.equal(pose.l.flare,57)
  assert.equal(pose.r.flare,57)
})
test('下肢锚点在快速几何与完整帧一致，十三个硬拉参数从字段声明生成',()=>{
  for(const m of lower){
    if(m!==squat){
      assert.equal(quickFields(m).length,13)
      for(const key of ['lumbar','thoracic','inward','preRise','posteriorTilt'])assert.ok(quickFields(m).some(f=>f.key===key))
    }
    const model=m.createModel(),p=m.makePreset(m.initial)
    for(const t of [0,.25,.5,.75,1]){
      const frame=model.solve(p,t),geometry=model.geometry(p,t)
      for(const [name,part] of Object.entries(m.display.parts)){
        for(const s of ['l','r']){
          const point=m.display.anchor(frame,name,s,part.keys[0])
          assert.ok(['x','y','z'].every(k=>Number.isFinite(point[k])))
          assert.deepEqual(point,m.display.anchor(geometry,name,s,part.keys[0]))
        }
      }
    }
  }
})
test('深蹲同帧基准与调参后的力矩、肌肉曲线使用相同指标',()=>{
  const model=squat.createModel(),base=squat.makePreset('high'),p=structuredClone(base)
  setQuickField(quickFields(squat).find(f=>f.key==='shin'),p,37)
  const metric=squat.display.metrics.find(x=>x.id==='knee'),t=.5
  const frame=model.solve(p,t),options=squat.readExtra({})
  for(const s of ['l','r']){
    assert.equal(metric.read(frame,s),metric.curve(p,t,model,s))
    assert.notEqual(metric.curve(base,t,model,s),metric.read(frame,s))
    assert.deepEqual(frame.simulation.recruitment[s].sums,model.muscleAt(p,t,s,options).sums)
    assert.notDeepEqual(model.muscleAt(base,t,s,options).sums,frame.simulation.recruitment[s].sums)
  }
})
