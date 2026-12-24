import test from 'node:test'
import assert from 'node:assert/strict'
import motion from '../src/motions/squat/index.js'
import {encode,decode} from '../src/core/motion.js'
test('squat upper estimates, coverage and missing data',()=>{
 const m=motion.createModel()
 for(const rack of ['high','low']){
  const p=motion.makePreset(rack)
  for(const pressure of [6,12])for(const hand of [0,-24.525,5]){
   const opts={pressure,hand}
   assert.equal(decode(motion,encode(motion,p,.5,{recruitment:opts})).extra.hand,hand)
   for(let i=0;i<=100;i++){
    const a=m.muscleAt(p,i/100,'r',opts)
    assert.equal(a.upperForces.length,28)
    assert.ok(a.upperForces.every(v=>Number.isFinite(v)&&v>=0))
    assert.ok(Number.isFinite(a.mf))
   }
  }
  assert.ok(m.muscleAt(p,.5,'r',{pressure:6}).mf>m.muscleAt(p,.5,'r',{pressure:12}).mf)
  assert.ok(m.muscleAt({...p,shift:2},.5,'r').upperForces.every(x=>x===null))
  assert.ok(m.muscleAt(p,.5,'r',{hand:24.525}).upperForces.slice(5).every(x=>x===null))
 }
})
