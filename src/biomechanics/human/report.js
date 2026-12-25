// v1 status describes the primary solve. This independent report includes
// secondary output coverage and explicit constraints, not human performance.
export function report(r,support){
 const rows=r.l&&r.r?[r.l,r.r]:[r,...(r.otherHeat?[r.otherHeat]:[])]
 const reasons=[],diagnostics=[]
 let count=0,missing=0,blocked=false,pending=false,estimated=false
 for(const row of rows){
  const values=row.sums??row.values??[]
  const n=Array.from(values).filter(Number.isFinite).length
  diagnostics.push({finite:n,expected:values.length,engine:row.engine??row.source,
   residualNm:row.residualNm,peak:row.stats?.peak,reserveNm:row.reserveNm,elbowNm:row.elbowNm,controls:row.controls,gripMarginN:row.pull?.gripMargin,
   pressurePa:(row.link?.air??row.pull?.air)?.pressurePa,volumeResidualM3:(row.link?.air??row.pull?.air)?.residual})
  count+=n
  missing+=values.length-n+Number(!values.length)
  if(row.upperPending||row.pending)pending=true
  if(row.over){blocked=true;reasons.push('背伸能力超限')}
  if(row.error==='capacity'){blocked=true;reasons.push('肌肉容量不足')}
  if(row.pull?.gripOk===false){blocked=true;reasons.push('单手握力超限')}
  if(row.pull?.air.limited){blocked=true;reasons.push('腹压目标超限')}
  if(row.gain>1||row.pull?.adapted){estimated=true;reasons.push('力量已适配')}
  if(row.hipExtrapolated){estimated=true;reasons.push('屈髋超出标称范围')}
  if(row.limited?.length){estimated=true;reasons.push('关节边界近似')}
  if(row.upperError||row.error)reasons.push(row.upperError||row.error)
  if(row.upperForces?.some(v=>!Number.isFinite(v)))reasons.push(row.upperSource||'上身数据不完整')
 }
 if(support?.error||support?.contacts.some(c=>c.marginN< -1e-6)){
  blocked=true;reasons.push(support.error||'摩擦超限')
 }
 if(support?.barResidual&&!support.barResidual.balanced)reasons.push('杠铃未平衡')
 const execution=['unsupported','skipped'].includes(r.status)?'skipped':pending?'pending':r.error?'failed':'solved'
 const coverage=count?missing?'partial':'complete':'none'
 const closed=support?.residual.balanced&&(!support.barResidual||support.barResidual.balanced)
 const ok=closed&&execution==='solved'&&coverage==='complete'&&!estimated&&!reasons.length
 return {execution,coverage,feasibility:blocked?'infeasible':ok?'feasible':'unknown',
  diagnostics,reasons:[...new Set(reasons)],scope:'modeled-static-constraints'}
}
