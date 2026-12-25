// Read the final muscle solution. Never turn observations, cohort means
// or comparator values into forces or capacity constraints.
const paths=['bflh','semiten','semimem']
export function posteriorReport(motor,side){
 const limb=motor[side]
 if(!limb?.fibers||!limb.q)return null
 const [hip,adduction,knee]=limb.q
 const axis=motor.ledger.find(r=>r.axis===side+'.hip')
 if(!axis)return null
 const rows=paths.map(id=>{
  const term=axis.terms.find(t=>t.id===side+'.'+id)
  const fiber=limb.fibers[id]
  // Zero-arm terms can be absent in the sparse ledger. Never infer a
  // zero length or a zero force when the observation is unavailable.
  const arm=-(term?.arm??0)
  return {id,lengthMM:term?.length==null?null:1000*term.length,armMM:1000*arm,
   wrapped:!!limb.routing[id]?.wraps.some(w=>w.id==='femoral_head'),
   passiveN:fiber.passiveN,activeN:fiber.activeN,
   passiveNm:arm*fiber.passiveN,activeNm:arm*fiber.activeN}
 })
 const sum=k=>rows.reduce((s,r)=>s+r[k],0)
 const passiveNm=sum('passiveNm'),activeNm=sum('activeNm')
 return {rows,hip,adduction,knee,passiveNm,activeNm,netNm:-axis.target,
  otherNm:-(axis.muscle+axis.preload)-passiveNm-activeNm,residualNm:-axis.error,
  // Angle span only. No interpolation between ultrasound postures.
  outsideLengthSpan:hip<0||hip>90||knee<0||knee>90,
  outsidePassiveSpan:hip<0||hip>85||knee<0||knee>135}
}
