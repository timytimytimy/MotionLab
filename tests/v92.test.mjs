import assert from 'node:assert/strict'
import test from 'node:test'
import {gunzipSync} from 'node:zlib'
import {readFileSync} from 'node:fs'
import {discSection} from '../src/biomechanics/human/section-load.js'
import {connectInverse} from '../src/biomechanics/human/inverse.js'
import {recordTrial,analyzeTrial} from '../src/simulation/trial.js'
import {detail} from '../src/presentation/physiology-panel.js'
import lift from '../src/motions/deadlift/index.js'
connectInverse(gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz')))
const near=(a,b,tol=1e-6)=>assert.ok(Math.abs(a-b)<tol,[a,b])
test('compressive centroid and signed resultant separate only with mixed stress',()=>{
 const c=(n,m)=>discSection(1,n,m).centre
 near(c(1000,0).pressureMM,0)
 near(c(8000,8).pressureMM,1)
 for(const dir of [-1,1]){
  const r=c(1000,4.75*dir)
  assert.ok(r.mixed)
  near(r.netMM,dir*4.75)
  near(r.pressureMM,dir*4.224,.01)
 }
 assert.equal(c(0,0).pressureMM,null)
})
test('selected side, three signed hamstring moments, other muscles and residual close the hip ledger',()=>{
 const t=recordTrial(lift,lift.makePreset('standard'),{},100,61)
 for(const f of analyzeTrial(lift,t)){
  for(const s of ['l','r']){
   const p=f.simulation.tissues[s].hip.posterior
   assert.equal(p.rows.length,3)
   const row=f.simulation.motor.ledger.find(x=>x.axis===s+'.hip')
   const terms=row.terms.filter(x=>p.rows.some(v=>s+'.'+v.id===x.id))
   near(p.passiveNm,-terms.reduce((z,x)=>z+x.passive,0))
   near(p.activeNm,-terms.reduce((z,x)=>z+x.active,0))
   near(p.passiveNm+p.activeNm+p.otherNm+p.residualNm,-row.target)
   assert.ok(p.rows.every(r=>r.lengthMM>0&&r.passiveN>=0))
  }
  if(f.index===5){
   const text=detail(f,'l',true)
   assert.match(text,/超出超声研究/)
   assert.match(text,/偏移方向相反/)
   assert.match(text,/股二头肌长头/)
   assert.match(text,/压力中心仅计受压区域/)
   assert.match(text,/髓核压力估算/)
   assert.match(text,/半腱肌受拉起点偏晚/)
   near(f.simulation.tissues.l.hip.posterior.passiveNm,75.60533,.001)
   break
  }
 }
 const low=analyzeTrial(lift,t,{level:3}).next().value
 assert.ok(!low.simulation.tissues)
 assert.doesNotMatch(detail(low,'l',true),/后侧链核验/)
})
