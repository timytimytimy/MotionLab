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
