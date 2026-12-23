import {test} from 'node:test'
import assert from 'node:assert/strict'
import {benchSource} from '../src/motions/bench/clip-source.js'
import {makePreset} from '../src/motions/bench/presets.js'

test('offline reach correction removes lockout discontinuity and preserves narrow-grip gaps',()=>{
  const source=benchSource({})
  const read=(key,t)=>source.read(makePreset(key),{t},100,2,-5,2.5)
  const frames=Array.from({length:241},(_,i)=>read('optimal',i/240))
  assert.ok(frames.every(r=>r.values.length===33 && r.sums.length===22))
  for(let i=1;i<frames.length;i++){
    assert.ok(Math.abs(frames[i].values[30]-frames[i-1].values[30])<120)
    assert.ok(Math.abs(frames[i].lowerMm-frames[i-1].lowerMm)<3)
  }
  assert.equal(frames[0].values[30],frames[240].values[30])
  assert.equal(read('narrow',.51).unreachable,true)
  assert.ok(read('narrow',1).values)
})

import {fallbackFrames} from '../src/motions/bench/fallback.js'
import examples from '../src/motions/bench/verified-clips.json' with {type:'json'}
import knots from '../src/motions/bench/fallback-knots.json' with {type:'json'}

test('browser reproduces the eight reference curves without bridging unreachable spans',()=>{
  for(const sample of examples){
    const rows=fallbackFrames(sample.parameters)
    assert.equal(rows.length,241)
    for(const [i,row] of rows.entries()){
      const ref=sample.frames[i]
      if(!ref||!row)assert.equal(row,ref)
      else assert.ok(row.every((n,j)=>Math.abs(n-ref[j])<.001))
    }
  }
})
test('bundled knots cover all stored configurations and interpolate only compatible settings',()=>{
  assert.equal(knots.length,53)
  for(const {parameters} of knots){
    const rows=fallbackFrames(parameters)
    assert.ok(rows.every(r=>!r||r.length===36&&r.every(Number.isFinite)))
  }
  const p=makePreset('optimal')
  p.grip=73
  const rows=fallbackFrames(p)
  assert.ok(rows[221][30]<.05)
  assert.equal(fallbackFrames(p),rows)
  p.r.flare=p.l.flare=60
  assert.equal(fallbackFrames(p),null)
})
