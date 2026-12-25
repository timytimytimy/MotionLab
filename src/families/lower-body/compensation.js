import {plan,parameter} from '../../../packages/engine/compensation.js'

export function evaluateLift(model,p,t,options){
 const frame=model.solve(p,t,options)
 const {support,recruitment:r,report}=frame.simulation
 const rows=[r.l,r.r]
 const pressure=r.l.link?.air.pressure??r.l.pull?.air.pressure
 const back=(r.l.backDrive??r.l.pull?.minPower??r.l.pull?.drive)/(r.l.backCap??r.l.pull?.backCap)
 const values=[frame.metrics.pitch,frame.equipment.bar.position[2]*100,
  support.contacts[0].point[2]*100,pressure,100*back,r.l.upperForces?.[0],r.l.sums?.[1],r.l.sums?.[0]]
 const approximate=rows.some(a=>a.hipExtrapolated||a.limited?.length)
 let reason
 if(!support.residual.balanced||!support.barResidual?.balanced)reason='支撑或杠铃未平衡'
 if(report.coverage!=='complete'||!values.every(Number.isFinite))reason='缺少有效肌力解'
 if(rows.some(a=>a.pull?.gripOk===false))reason='握力超限'
 else if(back>1+1e-7)reason='背伸能力超限'
 else if(rows.some(a=>a.error==='capacity'))reason='下肢力量不足'
 else if(report.feasibility==='infeasible'||rows.some(a=>a.gain>1.000001||a.pull?.adapted))reason='约束超限'
 if(reason)return {reason,values,approximate}
 const cost=Math.max(...rows.map(a=>{
  const groups=[a.stats,a.pull?.r.stats,a.pull?.wr.stats].filter(Boolean)
  const peak=Math.max(back,...groups.map(g=>g.peak))
  return peak**2+.08*(back**2+groups.reduce((n,g)=>n+g.effort,0))
 }))
 return {cost,values,approximate}
}

export function liftPlan(motion,model,pose,settings,mode,signal,progress){
 const pull=motion.display.pull,t=pull?motion.start:.5
 if(pose.shift)throw Error('本实验需要左右对称，请将横移设为 0。')
 if(!pull&&(!settings.coupling||!model.local.canCouple))throw Error('请启用联合求解，并使用支持本机 WASM 的版本。')
 if(!pull&&pose.grip!==(pose.rack==='high'?76:82))throw Error('请使用高杠 76 cm 或低杠 82 cm 握距。')
 if(pull&&pose.track!=='steady')throw Error('请选择合重心稳定轨迹。')
 const baseline={...settings,fixedCapacity:true,limit:100,backLimit:100}
 const restricted={...baseline}
 if(mode==='quad')Object.assign(restricted,{region:'quad',limb:'both',limit:60})
 else if(mode==='core'){
  restricted.backLimit=pull?80:50
  if(pull)restricted.pressure=6
  else{
   restricted.coupling={...settings.coupling}
   for(const k of ['wall','floor','diaphragm'])restricted.coupling[k]=Math.max(.2,settings.coupling[k]*.5)
  }
 }else if(mode==='custom')Object.assign(restricted,settings,{fixedCapacity:true})
 else throw Error('未知实验')
 const field=(k,...args)=>parameter(motion.fields.find(f=>f.key===k),...args)
 const axes=pull?[field('hip',4,.1),field('kneeStart',3,.08)]:[field('shin',4,.1,2),field('balance',2,.08)]
 return plan({pose,baseline,restricted,axes,signal,progress,evaluate:(p,o)=>evaluateLift(model,p,t,o)})
}
