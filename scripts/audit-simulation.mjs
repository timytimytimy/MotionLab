// Audit both legacy execution status and the whole-frame static report.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'

const bytes=gunzipSync(readFileSync(new URL('../vendor/clarabel/clarabel.wasm.gz',import.meta.url)))
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-6,`${a} != ${b}`)
const sides=['l','r']
for(const id of ['bench','squat','deadlift','sumo-deadlift']){
  const motion=(await import('../src/motions/'+id+'/index.js')).default
  const model=motion.createModel(),p=motion.makePreset(motion.initial)
  const bench=id==='bench',pull=id.endsWith('deadlift')
  if(!bench)model.local.connect(()=>{},bytes)
  let frames=0,complete=0,peak=0
  try{
    for(const frame of model.cycle(p,{steps:100})){
      const {chains,recruitment:r}=frame.simulation
      assert.equal(r.status,'ok')
      const rows=bench?[r.values]:sides.map(s=>r[s].sums)
      const width=bench?33:pull?56:47
      if(rows.every(row=>row.length===width&&row.every(Number.isFinite)))complete++
      frames++
      const source=bench?'assumed-equal-grip':'foot'
      const vertical=sides.reduce((sum,s)=>{
        const loads=chains[s].contacts.filter(c=>c.source===source)
        assert.equal(loads.length,1)
        return sum+loads[0].forceN[1]
      },0)
      const kg=frame.equipment.bar.massKg
      assert.equal(kg,100)
      assert.equal(frame.simulation.report.coverage,'complete')
      assert.ok(frame.simulation.support.residual.balanced)
      if(!bench){
        const {body,plateN}=frame.contact
        near(vertical+plateN,(kg+body.reduce((sum,[m])=>sum+m,0))*9.81)
        if(pull)near(r.l.pull.hand+r.r.pull.hand+plateN,kg*9.81)
      }else near(vertical,-kg*9.81)
      peak=Math.max(peak,Math.abs(vertical))
    }
    console.log(id,{frames,complete,peakAbsVerticalN:peak.toFixed(2)})
    assert.equal(frames,101)
    assert.equal(complete,frames)
    if(id==='squat'){
      const {report,recruitment:r}=model.solve(motion.makePreset('left'),.5).simulation
      assert.equal(report.coverage,'partial')
      assert.equal(report.feasibility,'unknown')
      assert.equal(r.status,'ok')
      for(const s of sides){
        assert.equal(r[s].upperForces.length,28)
        assert.ok(r[s].upperForces.every(x=>x===null))
      }
      console.log('shift +5cm',r.status,r.l.upperSource)
    }
    if(pull){
      const {report,recruitment:r}=model.solve(p,.5,{gripLimit:400}).simulation
      assert.equal(report.feasibility,'infeasible')
      assert.equal(r.status,'ok')
      for(const s of sides){
        assert.equal(r[s].pull.gripOk,false)
        near(r[s].pull.gripMargin,-90.5)
      }
      console.log('400N grip',r.status,r.l.pull.gripMargin)
    }
  }finally{model.local?.dispose?.()}
}
