import test from 'node:test'
import assert from 'node:assert/strict'
import {cases,parameters,library,loadKg} from '../src/easy/scenarios.js'
import {encode,decode} from '../src/core/motion.js'
import {compileHuman} from '../src/simulation/contract.js'
import squat from '../src/motions/squat/index.js'
import {readFileSync,readdirSync,existsSync} from 'node:fs'
import {samples} from '../src/easy/data.js'

test('Easy scenarios are legal Pro documents with distinct motion parameters',async()=>{
 let count=0
 for(const id in library){
  const motion=(await import('../src/motions/'+id+'/index.js')).default
  const model=motion.createModel(compileHuman({}))
  const seen=new Set()
  for(const s of cases(id)){
   const p=parameters(motion,s),doc=encode(motion,p,s.at??.5)
   assert.deepEqual(decode(motion,doc).parameters,p)
   if(s.cam)assert.ok(motion.display.cameras.some(c=>c.id===s.cam))
   assert.equal(seen.has(JSON.stringify(p)),false,id+' '+s.id)
   seen.add(JSON.stringify(p))
   for(const t of [0,s.at??.5,1]){
    const f=model.solve(p,t,{motor:true,column:true,kg:loadKg(id),massKg:loadKg(id),muscles:false,inverse:false})
    assert.ok(Object.values(f.joints).every(j=>j.world.every(Number.isFinite)))
   }
   count++
  }
  model.local?.dispose()
 }
 assert.equal(count,55)
})
test('Squat presets change measured posture, preserve leg lengths and support V92 inputs',()=>{
 const model=squat.createModel(compileHuman({}))
 try{
  const pose=(id,t)=>model.geometry(parameters(squat,cases('squat').find(s=>s.id===id)),t)
  const old={rack:'high',depth:96,shin:36,stance:40,toe:20,shift:0,balance:4,grip:76}
  assert.deepEqual(squat.validate({parameters:old}),squat.makePreset('high'))
  const before=pose('base',.5),after=pose('inward',.5)
  for(const side of ['l','r']){
   const a=before.legs[side],b=after.legs[side]
   assert.ok(Math.abs(b.K.x)<Math.abs(a.K.x)-.05)
   for(const k of ['H','A']){
    assert.ok(b[k].distanceTo(a[k])<1e-9)
    assert.ok(Math.abs(b.K.distanceTo(b[k])-a.K.distanceTo(a[k]))<1e-9)
   }
  }
  assert.equal(pose('rise',.4).pitch,pose('base',.4).pitch)
  const early=pose('rise',.65),standard=pose('base',.65)
  assert.ok(early.hip.y-standard.hip.y>early.bar.y-standard.bar.y+.01)
  assert.ok(early.pitch>standard.pitch)
  const stack=id=>model.solve(parameters(squat,cases('squat').find(s=>s.id===id)),.5,{motor:true,muscles:false}).stack
  assert.notDeepEqual(stack('extend').offsets,stack('base').offsets)
 }finally{model.local.dispose()}
})
const dir='dist/client'
if(existsSync(dir)&&readdirSync(dir).some(f=>f.startsWith('easy-')))test('Hosted Easy tables cover every frame, muscle, side and reference',()=>{
 for(const id in library){
  const file=readdirSync(dir).find(f=>f.startsWith('easy-'+id+'-'))
  const table=JSON.parse(readFileSync(dir+'/'+file))
  for(const s of cases(id)){
   const r=table[s.id]
   assert.deepEqual(r.groups,table.base.groups)
   assert.equal(r.values.length,samples)
   assert.ok(r.values.every(v=>v?.[0]===1&&v.length===1+r.groups.length*(id==='elbow-demo'?1:2)&&v.every(Number.isFinite)))
   if(s.id!=='base')assert.notDeepEqual(r.values,table.base.values)
  }
 }
})
