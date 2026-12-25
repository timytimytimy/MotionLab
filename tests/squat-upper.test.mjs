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
import {advance,contact,cavity} from '../src/motions/squat/wasm/coupling.js'
import {validateCoupling} from '../src/motions/squat/coupled-panel.js'
test('contact balance, nonnegative support, grip and pressure limits',()=>{
 const cfg=validateCoupling({})
 for(const preload of [-25,-15,0,10,510]){
  const c=contact({preload})
  assert.ok(c.back>=0&&Math.abs(c.balance)<1e-10)
  assert.ok(Math.abs(c.compression*c.gap)<1e-12)
  assert.equal(c.closed,preload<490.5)
 }
 assert.throws(()=>validateCoupling({wall:1.5}))
 const air=cavity(cfg)
 assert.ok(Math.abs(air.residual)<1e-12)
 for(const key of ['wall','floor','diaphragm'])assert.ok(cavity({...cfg,[key]:.6}).pressure>air.pressure)
 assert.ok(cavity({...cfg,shortening:.001}).pressure>air.pressure)
 const p=motion.makePreset('high')
 assert.deepEqual(decode(motion,encode(motion,p,.5,{recruitment:{coupling:cfg}})).extra.coupling,cfg)
 const m=motion.createModel()
 assert.ok(m.muscleAt(p,.5,'r',{coupling:cfg}).upperForces.every(v=>v===null))
 assert.notEqual(m.supportAt(p,15)[1],m.supportAt(p,0)[1])
})
test('paired chain is stationary without a perturbation or drive loss',()=>{
 const config={...validateCoupling({}),pitch:33,rack:'high',pulse:0,loss:0}
 const base={drive:.51,gain:10,perNm:.033}
 assert.ok(advance(config,base).every(r=>Math.abs(r.barMm)<1e-7))
 const r=advance({...config,loss:.2},base)[40]
 assert.ok(r.lumbar>0&&r.thoracic>0&&r.scapula>0&&r.barMm>0)
})

test('深蹲默认联合参数和肌群顺序，保留手动导入',()=>{
 const {defaultCoupling,inspector:{regions}}=motion.display
 assert.deepEqual(defaultCoupling,validateCoupling({}))
 assert.deepEqual(regions.filter(r=>r.expanded).map(r=>r.keys[0]),['glute','quad','erector_spinae'])
 assert.ok(regions.slice(3).every(r=>!r.expanded&&r.preview===0))
 const manual={pressure:6,hand:5}
 const restored=decode(motion,encode(motion,motion.makePreset('high'),.5,{recruitment:manual})).extra
 assert.equal(restored.coupling,undefined)
 assert.equal(restored.pressure,6)
})
