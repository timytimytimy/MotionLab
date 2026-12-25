import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync, mkdtempSync, rmSync, cpSync, symlinkSync, existsSync } from 'node:fs'
import { join,resolve } from 'node:path'
import { tmpdir } from 'node:os'
import { execFileSync } from 'node:child_process'
import {pathToFileURL} from 'node:url'
import bench from '../src/motions/bench/index.js'
import { defineMotion, decode, encode, phaseIndex, stepTime, storageKey } from '../src/core/motion.js'
import {parseGLB} from '../src/human/skeleton.js'

test('接口校验拒绝重名参数、无效阶段、未知预设和错误接口版本',()=>{
  for(const change of [
    {fields:[...bench.fields,bench.fields[0]]},{apiVersion:99},
    {id:'../bad'},{initial:'missing'},{duration:0},{phases:bench.phases.slice(0,-1)}
  ])assert.throws(()=>defineMotion({...bench,...change}))
})
test('时间轴按动作包阶段定位',()=>{
  assert.deepEqual([0,.46,.56,1].map(x=>phaseIndex(bench,x)),[0,1,2,2])
  assert.equal(stepTime(bench,.2,1),.51)
  assert.equal(stepTime(bench,.51,1),1)
  assert.equal(stepTime(bench,.8,-1),.51)
})
test('版本化存档可读旧卧推 JSON，校验时间、重量与动作身份',()=>{
  const legacy=JSON.parse(readFileSync('examples/left-scapula.json'))
  const {parameters}=decode(bench,legacy)
  assert.equal(parameters.l.retract,-8)
  const file=encode(bench,parameters,.51,{massKg:120})
  assert.equal(file.motionId,'bench')
  const {motionId,...old}=file
  assert.deepEqual(decode(bench,old),decode(bench,file))
  for(const invalid of [{massKg:-1},{motionId:'other'},{time:1.1},{version:'bad'}])
    assert.throws(()=>decode(bench,{...file,...invalid}))
})
test('新动作包自动进入同页注册表，删除后清理兼容入口',async()=>{
  const tmp=mkdtempSync(join(tmpdir(),'motionlab-'))
  try{
    for(const name of ['scripts','packages','src','build.mjs','package.json'])cpSync(name,join(tmp,name),{recursive:true})
    // Require that an installation without native model files or the plugin can build.
    rmSync(join(tmp,'packages/adapter-opensim'),{recursive:true,force:true})
    cpSync('vendor/clarabel',join(tmp,'vendor/clarabel'),{recursive:true})
    for(const name of ['node_modules','assets'])symlinkSync(resolve(name),join(tmp,name),'junction')
    const run=(...args)=>execFileSync(process.execPath,args,{cwd:tmp,stdio:'pipe'})
    run('scripts/new-motion.mjs','test-elbow','测试屈肘')
    assert.throws(()=>run('scripts/new-motion.mjs','test-elbow'))
    const elbow=(await import(pathToFileURL(join(tmp,'src/motions/test-elbow/index.js')))).default
    assert.equal(elbow.id,'test-elbow')
    assert.equal(elbow.name,'测试屈肘')
    assert.equal(elbow.task.kind,'hinge')
    assert.equal(readFileSync(join(tmp,'src/motions/test-elbow/guide.html'),'utf8'),
      readFileSync('src/motions/elbow-demo/guide.html','utf8'))
    assert.notEqual(storageKey(bench),storageKey(elbow))
    const p=elbow.makePreset('normal')
    const data=encode(elbow,p,.5)
    assert.deepEqual(decode(elbow,data).parameters,p)
    assert.throws(()=>decode(bench,data))
    assert.throws(()=>decode(elbow,encode(bench,bench.makePreset(bench.initial),0)))
    const raw=readFileSync('assets/human-muscle-rig.glb')
    const rig=elbow.createModel(parseGLB(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length)))
    assert.equal(rig.solve(p,0).angle,0)
    assert.equal(rig.solve(p,.5).angle,100)
    assert.equal(rig.solve(p,1).angle,0)
    run('build.mjs')
    const html=name=>readFileSync(join(tmp,'dist',name+'.html'),'utf8')
    assert.ok(html('index').includes('id="motionMenu"'))
    assert.ok(html('index').includes('测试屈肘'))
    assert.ok(html('test-elbow').includes('#motion=test-elbow'))
    assert.ok(html('test-elbow').includes('测试屈肘'))
    assert.ok(!html('test-elbow').includes('腕背伸'))
    rmSync(join(tmp,'src/motions/test-elbow'),{recursive:true})
    // Leave other packages intact if this test is run in an extended editor.
    run('build.mjs')
    assert.ok(!existsSync(join(tmp,'dist/test-elbow.html')))
    assert.ok(!html('index').includes('测试屈肘'))
  }finally{rmSync(tmp,{recursive:true,force:true})}
})
