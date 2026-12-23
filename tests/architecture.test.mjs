import test from 'node:test'
import assert from 'node:assert/strict'
import {readdirSync,readFileSync} from 'node:fs'
import {join} from 'node:path'
import {defineMotion,decode,encode} from '../src/core/motion.js'
import {metricText,quickFields} from '../src/core/descriptors.js'
import {chartPaths} from '../src/presentation/chart.js'
import {sampleSeries} from '../src/presentation/series.js'
import {externalMoments,verticalForce} from '../src/biomechanics/load.js'
import demo from '../src/motions/elbow-demo/index.js'
import bench from '../src/motions/bench/index.js'

// A shared layer must never have to know the list of installed packages.
test('公共层不反向依赖任何动作包，骨架与力学层不依赖界面或材质',()=>{
  for(const layer of ['core','kinematics','human','simulation','biomechanics','render','presentation']){
    const dir='src/'+layer
    for(const file of readdirSync(dir,{recursive:true}).filter(s=>s.endsWith('.js'))){
      const code=readFileSync(join(dir,file),'utf8')
      assert.doesNotMatch(code,/['"][^'"]*\/motions\//,file)
      if(layer!=='presentation')assert.doesNotMatch(code,/['"][^'"]*\/presentation\//,file)
      if(['core','kinematics','human','simulation','biomechanics'].includes(layer))
        assert.doesNotMatch(code,/\b(document|window)\.[A-Za-z_]|['"][^'"]*\/render\//,file)
    }
  }
})
test('每个已安装的包独立生成姿态帧，默认指标均有数值',async()=>{
  for(const item of readdirSync('src/motions',{withFileTypes:true})){
    if(!item.isDirectory()||item.name.startsWith('.'))continue
    const {default:m}=await import('../src/motions/'+item.name+'/index.js')
    const frame=m.createModel().solve(m.makePreset(m.initial),m.start)
    assert.equal(frame.motionId,m.id)
    assert.equal(frame.schema,'motionlab.frame/1')
    for(const metric of m.display?.metrics??[]){
      for(const side of m.display.bilateralMetrics?['l','r']:[undefined])
        assert.ok(Number.isFinite(metric.read(frame,side)),metric.id)
    }
  }
})
test('无效分组、控制点、重复机位、越界快捷参数和失效选项在注册时失败',()=>{
  for(const invalid of [
    {groups:[]},{metrics:[{id:'x',label:'无读取函数'}]},
    {parts:{hand:{name:'手',keys:['missing']}}},{quick:[{key:'grip',min:0}]},
    {cameras:[bench.display.cameras[0],bench.display.cameras[0]]}
  ])assert.throws(()=>defineMotion({...bench,display:{...bench.display,...invalid}}))
  assert.throws(()=>defineMotion({...demo,fields:[demo.fields[0],{...demo.fields[1],options:[]}]}))
  const quick=quickFields(bench)
  assert.equal(quick.find(x=>x.key==='palm').max,35)
  assert.equal(bench.fields.find(x=>x.key==='palm').max,90)
})
test('屈肘无需编辑器，选项、存档、读数与曲线使用同一规则',()=>{
  const model=demo.createModel(),params=demo.makePreset('normal')
  const metric=demo.display.metrics[0]
  assert.equal(decode(demo,encode(demo,{angle:100},.5)).parameters.rhythm,'smooth')
  assert.throws(()=>encode(demo,{...params,rhythm:'bad'},.2))
  const variants=['smooth','steady'].map(rhythm=>{
    const p={...params,rhythm}
    const curve=sampleSeries(metric,p,model)
    for(let i=0;i<=200;i+=25)assert.equal(curve[i],model.solve(p,i/200).angle)
    assert.equal(metricText(metric,model.solve(p,.5)),'100.0°')
    return curve
  })
  assert.notEqual(variants[0][25],variants[1][25])
  assert.equal(variants[1][25],25)
  const signed=chartPaths([-20,12,null,0],[0,0,0,0])
  assert.ok(signed.bottom<=-20&&signed.top>=12)
  assert.doesNotMatch(signed.live,/NaN|Infinity/)
})
test('通用重力力矩不依赖上肢命名',()=>{
  const m=externalMoments(['hip','knee'],{hip:{x:0,z:0},knee:{x:.3,z:0}},{x:.3,z:.4},verticalForce(100,2))
  assert.equal(m.hip,245.25)
  assert.ok(Math.abs(m.knee-196.2)<1e-9)
})
