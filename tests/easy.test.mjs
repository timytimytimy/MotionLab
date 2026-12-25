import test from 'node:test'
import assert from 'node:assert/strict'
import {cases,parameters,library,loadKg} from '../src/easy/scenarios.js'
import {encode,decode} from '../src/core/motion.js'
import {compileHuman} from '../src/simulation/contract.js'
import squat from '../src/motions/squat/index.js'
import {readFileSync,readdirSync,existsSync} from 'node:fs'
import {samples,trialFor,phaseAt,elapsed,pairFor,complete} from '../src/easy/data.js'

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
 assert.equal(count,103)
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
   for(const ref of Object.values(table)){
    const pair=pairFor(r,ref)
    assert.ok(complete(pair.current)&&complete(pair.reference),id+'/'+s.id)
    assert.equal(pair.current.seconds,pair.reference.seconds)
    assert.equal(pair.paced,!!(ref.gaps||r.gaps))
    assert.equal(pairFor(r,ref,true).current,r)
   }
   if(r.paced){
    assert.deepEqual(r.paced.groups,r.groups)
    assert.equal(r.paced.seconds,r.seconds)
    assert.ok(!r.paced.gaps)
   }
   const limited=r.values.flatMap((v,i)=>v?.[0]===0?[i]:[])
   // Known infeasible start. Keep the gap visible and guard every other sample.
   if(id==='deadlift'&&s.id==='lowFar'){
    assert.deepEqual(limited,[3,4,5,6,7,8,9,10,11])
    assert.ok(limited.every(i=>r.gaps[i]>.1))
   }else assert.deepEqual(limited,[])
   assert.ok(r.values.every(v=>[0,1].includes(v?.[0])&&v.length===1+r.groups.length*(id==='elbow-demo'?1:2)&&v.every(Number.isFinite)))
   if(s.id!=='base')assert.notDeepEqual(r.values,table.base.values)
  }
 }
})

test('Easy isolate stance, grip and elbow preference from their combinations',async()=>{
 const bench=(await import('../src/motions/bench/index.js')).default
 const preset=(m,id)=>parameters(m,cases(m.id).find(v=>v.id===id))
 const narrow=preset(bench,'narrow')
 const paired=preset(bench,'narrowTuck')
 assert.equal(narrow.grip,48)
 assert.deepEqual(paired,{...narrow,l:{...narrow.l,flare:45},r:{...narrow.r,flare:45}})
 assert.deepEqual(preset(squat,'wideOnly'),{...squat.makePreset('high'),stance:56})
 for(const id of Object.keys(library)){
  const entries=cases(id)
  assert.equal(new Set(entries.map(x=>x.id)).size,entries.length)
  assert.equal(new Set(entries.map(x=>x.name)).size,entries.length)
  if(id!=='elbow-demo')assert.deepEqual(library[id].map(x=>x[1].length),[6,6,6,6])
 }
})
test('Ascent-only knee motion and grounded hip rise occur in their intended phases',async()=>{
 for(const id of ['deadlift','sumo-deadlift','squat']){
  const m=(await import('../src/motions/'+id+'/index.js')).default
  const model=m.createModel(compileHuman({}))
  try{
   const pose=(key,t)=>model.geometry(parameters(m,cases(id).find(s=>s.id===key)),t)
   const squat=id==='squat',test=squat?'collapse':'inward',time=squat?.66:.1
   const A=pose('base',time),B=pose(test,time)
   for(const side of ['l','r']){
    const x=A.legs[side],y=B.legs[side]
    assert.ok(Math.abs(y.K.x)<Math.abs(x.K.x)-.03)
    for(const k of ['A','H'])assert.ok(Math.abs(x.K.distanceTo(x[k])-y.K.distanceTo(y[k]))<1e-8)
   }
   if(squat){
    for(const t of [.3,.5,.54,.9])assert.ok(pose(test,t).legs.l.K.distanceTo(pose('base',t).legs.l.K)<1e-8)
   }else{
    const start=pose('rise',0)
    for(const t of [.01,.02,.03,.04])assert.ok(start.bar.distanceTo(pose('rise',t).bar)<1e-9)
    assert.ok(Math.abs(pose('rise',.04).hip.y-start.hip.y-.03)<1e-8)
    assert.ok(pose('rise',.10).bar.y>start.bar.y)
   }
  }finally{model.local?.dispose()}
 }
})

test('Matched pacing keeps the original poses, mass and duration and never masks a failed trial',async()=>{
 const motion=(await import('../src/motions/deadlift/index.js')).default
 const scene=cases('deadlift').find(s=>s.id==='lowFar')
 const a=trialFor(motion,scene),b=trialFor(motion,scene,true)
 assert.equal(a.loadKg,b.loadKg)
 assert.equal(a.frames.at(-1).seconds,b.frames.at(-1).seconds)
 assert.ok(b.frames[1].seconds>a.frames[1].seconds)
 b.frames.forEach(({seconds,...row},i)=>{
  assert.deepEqual({...row,seconds:a.frames[i].seconds},a.frames[i])
  assert.ok(Math.abs(phaseAt(elapsed(i/60))-i/60)<1e-8)
  if(i)assert.ok(seconds>b.frames[i-1].seconds)
 })
 const failed={gaps:[1],paced:{values:Array(samples).fill([0,5])}}
 const ok={paced:{values:Array(samples).fill([1,5])}}
 assert.equal(pairFor(failed,ok).current,failed)
 assert.equal(pairFor(ok,failed).reference,failed)
})
test('Tension is independent of the comparison. A tiny signed change stays neutral on both sides',async()=>{
 const {displayTint}=await import('../src/easy/colors.js')
 const {relativeTint,neutral,forceTint}=await import('../src/render/palette.js')
 for(const a of [null,5,600,998,1002,2000])assert.equal(displayTint(a,1000),forceTint(1000/3500))
 for(const [a,b] of [[5,0],[0,10],[999,1019],[1000,995],[null,500]])assert.equal(relativeTint(a,b),neutral)
 assert.equal(relativeTint(1500,1000),0x278dff)
 assert.equal(relativeTint(1000,1500),0xff313f)
 assert.equal(displayTint(1000,1500,{reference:true}),forceTint(1000/3500))
 assert.equal(displayTint(1000,1500,{absolute:false}),0xff313f)
})
