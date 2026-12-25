import test from 'node:test'
import assert from 'node:assert/strict'
import {readdirSync,readFileSync} from 'node:fs'
import {build} from 'esbuild'
import {compile,createSession,recruitMuscles} from '../packages/engine/index.js'

const body={schema:'motionlab.body/1',id:'mass/1',mass:2}
const task={schema:'motionlab.task/1',id:'slide/1',bindBody:({mass})=>({
 duration:1,
 pose:(p,t)=>({x:t*(p.distance??1)}),
 loads:f=>({chain:{points:{pivot:[0,0,0]},contacts:[
  {point:[f.x,0,0],forceN:[0,-9.81*mass,0],path:['pivot']}]}}),
 recruit:f=>recruitMuscles({arms:[[.05]],capacity:[600],passive:[0],demand:[f.moments.chain.pivot]}),
 advance(f,prev,dt,o){
  const h=prev??{total:0}
  h.total+=dt
  if(o.fail)h.total=NaN
  f.history=h
  return h
 }
})}
test('独立会话的状态、重放、失败回滚与取消',async()=>{
 const model=compile(body,task)
 const a=createSession(model),b=createSession(model)
 const frame=a.step({},.5)
 assert.equal(frame.simulation.chains.chain.momentsNm.pivot[2],-9.81)
 // Check the balance in N·m using the static solver's documented tolerance.
 assert.ok(Math.abs(frame.simulation.recruitment.y[0]*.05-9.81)<1e-5)
 frame.history.total=20
 const point=a.snapshot()
 assert.equal(point.state.history.total,.5)
 assert.equal(b.snapshot().state.index,0)
 const trial=[{dt:.25},{dt:.25}]
 const rows=await Array.fromAsync(a.analyze(trial))
 assert.equal(rows[1].history.total,1)
 await assert.rejects(Array.fromAsync(a.analyze(trial,AbortSignal.abort())))
 assert.throws(()=>a.step({options:{fail:true}},.1))
 assert.deepEqual(a.snapshot(),point)
 b.restore(point)
 assert.deepEqual(a.step({},.25),b.step({},.25))
 for(const other of [compile({...body,mass:3},task),compile(body,task,{id:'other'}),compile(body,{...task,id:'other'})])
  assert.throws(()=>createSession(other).restore(point))
 assert.throws(()=>b.restore({...point,state:{...point.state,seconds:-1}}))
 assert.throws(()=>b.solve({},.5,{inverse:true}),/backend/)
 a.dispose()
 assert.throws(()=>a.solve({},0))
 assert.throws(()=>a.restore(point))
 assert.throws(()=>compile(body,{}))
})

test('引擎全部入口的传递依赖只允许包内文件',async()=>{
 const root='packages/engine/'
 const files=readdirSync(root,{recursive:true}).filter(f=>f.endsWith('.js')).map(f=>root+f)
 const {metafile}=await build({entryPoints:files,metafile:true,write:false,bundle:true,
  outdir:'tmp-check',platform:'neutral',format:'esm'})
 for(const f of Object.keys(metafile.inputs)){
  assert.ok(f.startsWith(root),f)
  if(!f.endsWith('inverse-bytes.js'))assert.doesNotMatch(readFileSync(f,'utf8'),
   /\b(document|window|Worker|motionId|bench|squat|deadlift|three|OpenSim|MuJoCo|neck_01|thigh_l|spine_01)\b|\bimport\s*\(/i,f)
 }
})
test('人体与数值适配器不能引入动作族、界面或可选运行库',async()=>{
 for(const root of ['src/biomechanics/human/','packages/optimizer-clarabel/']){
  const files=readdirSync(root,{recursive:true}).filter(f=>f.endsWith('.js')).map(f=>root+f)
  const {metafile}=await build({entryPoints:files,metafile:true,write:false,bundle:true,
   outdir:'tmp-check',format:'esm'})
  for(const f of Object.keys(metafile.inputs)){
   assert.doesNotMatch(f,/^src\/(motions|families|render|presentation|simulation|tasks)\/|^(vendor\/opensim|packages\/adapter-opensim)\//)
   if(root.startsWith('packages'))assert.doesNotMatch(f,/^(src|node_modules)\//)
  }
 }
})
