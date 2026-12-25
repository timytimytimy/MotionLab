// Fixed wrench, moving reporting origin. For |dr| <= r,
// |delta M| <= r |F|, for a fixed scalar axis or the full vector norm.
// Aggregate the bounds over ALL samples, not only the nominal peak frame.
export function peakDemand(samples,radiusM){
 if(!samples.length||!Number.isFinite(radiusM)||radiusM<0)throw RangeError('需要有效样本和定位误差')
 let lower=0,upper=0,value=-1,index
 for(const [i,[m,f]] of samples.entries()){
  if(!Number.isFinite(m)||!Number.isFinite(f)||f<0)throw RangeError('负荷数据无效')
  const x=Math.abs(m),d=f*radiusM
  if(x>value){value=x;index=i}
  lower=Math.max(lower,x-d)
  upper=Math.max(upper,x+d)
 }
 return {value,index,lower,upper}
}
export function compareDemand(a,b,radiusM){
 const before=peakDemand(a,radiusM),after=peakDemand(b,radiusM)
 const change=after.value-before.value
 const lower=after.lower-before.upper,upper=after.upper-before.lower
 const direction=lower>0?'up':upper<0?'down':'uncertain'
 return {before,after,change,lower,upper,direction}
}
