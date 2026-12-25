import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import assert from 'node:assert/strict'
import conv from '../../src/motions/deadlift/index.js'
import sumo from '../../src/motions/sumo-deadlift/index.js'
const bytes=gunzipSync(readFileSync('vendor/clarabel/clarabel.wasm.gz'))
console.log('动作,模式,秒,腹压kPa,疲劳比例,腰屈度,提髋cm,L4L5压缩N,剪切N,主动Nm,韧带Nm,筋膜Nm,被动肌Nm,盘Nm,腹压Nm,局部刚度Nm每弧度,前区MPa,后区MPa,左臀大肌N,左腘绳肌N,躯干适配,下肢适配,残差Nm')
for(const m of [conv,sumo]){
 const model=m.createModel(),p=m.makePreset('standard')
 model.local.connect(()=>{},bytes)
 for(const mode of ['静态','仅疲劳','疲劳加扰动']){
  const collapse=mode!=='静态'
  const o={column:true,kg:180,collapse,loss:mode==='仅疲劳'?0:65,power:1.8,gripLimit:1000}
  for(let i=0;i<=100;i++){
   const f=model.solve(p,i/100,o),leg=f.simulation.recruitment.l,k=leg.pull,d=k.all[1]
   assert.ok(k.residual<1e-5&&!k.unbalanced&&k.all.every(x=>x.residualN<1e-5))
   console.log([m.id,mode,i/25,k.air.pressure,k.event?.fatigue??0,k.lumbarDeg,k.event?.hipDelta??0,d.compression,d.shear,d.active,d.ligament,d.fascia,d.muscle,d.disc,d.pressure,d.stiffness,d.stress.front,d.stress.rear,leg.sums[0],leg.sums[2],+k.scaled,+(leg.gain>1),k.residual].map(x=>typeof x==='number'?+x.toPrecision(7):x).join(','))
  }
 }
}
