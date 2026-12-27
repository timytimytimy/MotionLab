import {test} from 'node:test'
import assert from 'node:assert/strict'
import archived from '../../experiments/squat/squat.json' with {type:'json'}
import {legs,templates} from '../scripts/web_squat.mjs'

test('symmetric geometry matches archived Web high and low bar paths before loading',()=>{
 const r=Math.PI/180
 for(const {params:p,frames} of Object.values(archived)){
  for(const frame of frames){
   const t=frame.s/4,f=.5-.5*Math.cos(Math.PI*Math.min(1,t/.46,(1-t)/.46))
   const sweep=Math.sin(f*Math.PI/2)
   const [H,K,A]=legs(p.stance/100,p.toe,{angle:f*p.depth*r,sweep},(4+(p.shin-4)*sweep)*r)
   const a=H.map((x,i)=>x-K[i]),b=K.map((x,i)=>x-A[i])
   const dot=a.reduce((sum,x,i)=>sum+x*b[i],0)
   assert.ok(Math.abs(Math.acos(dot/(Math.hypot(...a)*Math.hypot(...b)))/r-frame.knee)<1e-5)
   assert.ok(Math.abs(Math.atan2(K[2],K[1]-A[1])/r-frame.ankle)<1e-5)
  }
 }
})
test('templates cover the requested COM excursion without a bar',()=>{
 const data=templates()
 assert.equal(data.barKg,0)
 assert.equal(data.clips.length,25)
 for(const {frames} of data.clips){
  assert.ok(frames[0].height-frames.at(-1).height>=.321)
  assert.ok(frames.every((x,i)=>Number.isFinite(x.pitch)&&(!i||x.height<frames[i-1].height)))
 }
})

test('torso pitch and timing can vary independently',async()=>{
 const {factorial}=await import('../scripts/web_squat.mjs')
 const {clips}=factorial()
 assert.equal(clips.length,20)
 for(const {frames} of clips){
  assert.ok(frames[0].height-frames.at(-1).height>=.321)
  assert.ok(frames.every((x,i)=>!i||x.height<frames[i-1].height))
 }
 assert.deepEqual(clips[0].frames,clips[1].frames)
 assert.notEqual(clips[0].down,clips[1].down)
 assert.notEqual(clips[0].frames[40].pitch,clips[2].frames[40].pitch)
})

test('zero-load generator projects with editor support and keeps the scaled bone lengths',async()=>{
 const {unloaded}=await import('../scripts/web_squat.mjs')
 const {bodyProfile}=await import('../../src/human/body.js')
 const {thigh,shin}=bodyProfile().dimensions
 const profile={femur:1.04,tibia:.96,hip:.98,torso:1.03}
 const dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]))
 for(const f of [0,.2,.5,.75,.95]){
  const frame=unloaded(.4,30,f,39,0,120,profile)
  assert.ok(Math.abs(frame.copZ-.045)<1e-10)
  assert.ok(Math.abs(frame.share-50)<1e-10)
  assert.ok(Math.abs(dist(frame.H,frame.K)-thigh*profile.femur)<1e-10)
  assert.ok(Math.abs(dist(frame.K,frame.A)-shin*profile.tibia)<1e-10)
 }
})

test('personalized Web references preserve height, change the actual bones and distinguish knee placement',async()=>{
 const {matched,fullCycle}=await import('../scripts/web_profiles.mjs')
 const entries=matched()
 const long=entries[0][1],short=entries[8][1]
 assert.equal(long.subject.inputs.height,short.subject.inputs.height)
 assert.ok(long.subject.actual.femur>short.subject.actual.femur)
 assert.ok(long.subject.actual.hipToNeck<short.subject.actual.hipToNeck)
 assert.notEqual(long.subject.mass.thigh,short.subject.mass.thigh)
 const a=fullCycle(long),b=fullCycle(entries[1][1])
 assert.equal(a.frames.length,207)
 assert.deepEqual(a.frames[0].slice(1),a.frames.at(-1).slice(1))
 assert.ok(Math.abs(a.frames[0][11]-a.frames[92][11]-.38)<1e-10)
 assert.ok(a.frames[92][12]-b.frames[92][12]>1)
 assert.equal(fullCycle(entries[2][1]),null)
})
